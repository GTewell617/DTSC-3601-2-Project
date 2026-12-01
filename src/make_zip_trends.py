"""
ZIP-code price trends for the Charlotte metro (gentrification signal chart).

Reads the cleaned sales data from S3, calculates median price per square foot
for each ZIP code and year, and measures growth between START_YEAR and END_YEAR.
ZIP codes that started below the metro's typical price AND grew faster than the
metro's typical growth are flagged as "Lower-cost, fast-rising".

Saves two files to S3 for Tableau:
    data/processed/charlotte_zip_price_growth.csv   (one row per ZIP: quadrant chart + map)
    data/processed/charlotte_zip_trends_by_year.csv (one row per ZIP and year: line charts)

Run from the repo root (needs AWS access, like the other scripts):
    python3 src/make_zip_trends.py
"""
import pandas as pd

from s3_utils import read_csv, write_csv


START_YEAR = 2020
END_YEAR = 2024        # matches the rest of the project; change to 2025 to extend
MIN_SALES = 20         # minimum sales in a ZIP in BOTH years to be included

# Charlotte metro counties in NC (FIPS -> name)
CHARLOTTE_COUNTIES = {
    "37119": "Mecklenburg", "37025": "Cabarrus", "37071": "Gaston",
    "37179": "Union", "37097": "Iredell", "37109": "Lincoln",
    "37159": "Rowan", "37045": "Cleveland", "37167": "Stanly",
}


def format_code(series, width):
    # Turn numeric codes (e.g. 28204.0) into fixed-width strings ("28204")
    return (
        pd.to_numeric(series, errors="coerce")
        .astype("Int64")
        .astype("string")
        .str.zfill(width)
    )


def make_zip_trends():
    df = read_csv(
        "data/processed/nc_housing_cleaned.csv",
        parse_dates=["last_sold_date"],
        low_memory=False
    )
    print("Cleaned sales loaded:", len(df))

    # Charlotte metro only
    df["county_fips"] = format_code(df["county_fips"], 5)
    df = df[df["county_fips"].isin(CHARLOTTE_COUNTIES)].copy()
    df["county_name"] = df["county_fips"].map(CHARLOTTE_COUNTIES)
    df["zip"] = format_code(df["zip"], 5)
    df["year"] = df["last_sold_date"].dt.year

    # Price per square foot (drop obviously bad values)
    df = df[(df["sqft"] >= 300) & (df["last_sold_price"] > 0)].copy()
    df["price_per_sqft"] = df["last_sold_price"] / df["sqft"]
    df = df[df["price_per_sqft"].between(20, 2000)]
    df = df.dropna(subset=["zip", "year"])

    print("Charlotte metro sales used:", len(df))
    print("\nSales per year (last-sold data: earlier years have fewer homes):")
    print(df["year"].value_counts().sort_index().to_string())

    # ---- One row per ZIP and year ----
    by_year = (
        df.groupby(["zip", "year"])
        .agg(
            county_name=("county_name", lambda s: s.mode().iat[0]),
            sales=("price_per_sqft", "size"),
            median_price_per_sqft=("price_per_sqft", "median"),
            median_sale_price=("last_sold_price", "median"),
            lat=("lat", "median"),
            lng=("lng", "median"),
        )
        .reset_index()
    )

    # ---- One row per ZIP: start vs end year ----
    start = by_year[by_year["year"] == START_YEAR].set_index("zip")
    end = by_year[by_year["year"] == END_YEAR].set_index("zip")

    growth = pd.DataFrame({
        "county_name": end["county_name"],
        f"sales_{START_YEAR}": start["sales"],
        f"sales_{END_YEAR}": end["sales"],
        f"price_per_sqft_{START_YEAR}": start["median_price_per_sqft"],
        f"price_per_sqft_{END_YEAR}": end["median_price_per_sqft"],
        f"median_price_{START_YEAR}": start["median_sale_price"],
        f"median_price_{END_YEAR}": end["median_sale_price"],
        "lat": end["lat"],
        "lng": end["lng"],
    }).dropna(subset=[f"price_per_sqft_{START_YEAR}", f"price_per_sqft_{END_YEAR}"])

    # Keep ZIPs with enough sales in both years for reliable medians
    growth = growth[
        (growth[f"sales_{START_YEAR}"] >= MIN_SALES)
        & (growth[f"sales_{END_YEAR}"] >= MIN_SALES)
    ].copy()

    growth["pct_growth"] = (
        growth[f"price_per_sqft_{END_YEAR}"] / growth[f"price_per_sqft_{START_YEAR}"] - 1
    ) * 100

    # Quadrants, split at the metro medians across the included ZIPs
    price_cut = growth[f"price_per_sqft_{START_YEAR}"].median()
    growth_cut = growth["pct_growth"].median()

    def quadrant(row):
        lower = row[f"price_per_sqft_{START_YEAR}"] < price_cut
        faster = row["pct_growth"] > growth_cut
        if lower and faster:
            return "Lower-cost, fast-rising"
        if lower:
            return "Lower-cost, slower-rising"
        if faster:
            return "Higher-cost, fast-rising"
        return "Higher-cost, slower-rising"

    growth["quadrant"] = growth.apply(quadrant, axis=1)
    growth["start_price_cutoff"] = price_cut
    growth["growth_cutoff"] = growth_cut
    growth = growth.reset_index().rename(columns={"index": "zip"})

    # Round for readability (keep lat/lng precise for maps)
    round_cols = [c for c in growth.columns if c.startswith(("price_per_sqft", "median_price"))]
    growth[round_cols + ["pct_growth", "start_price_cutoff", "growth_cutoff"]] = (
        growth[round_cols + ["pct_growth", "start_price_cutoff", "growth_cutoff"]].round(2)
    )
    by_year[["median_price_per_sqft", "median_sale_price"]] = (
        by_year[["median_price_per_sqft", "median_sale_price"]].round(2)
    )

    write_csv(growth, "data/processed/charlotte_zip_price_growth.csv")
    write_csv(by_year, "data/processed/charlotte_zip_trends_by_year.csv")

    print(f"\nZIP codes with at least {MIN_SALES} sales in {START_YEAR} and {END_YEAR}: {len(growth)}")
    print(f"Metro median {START_YEAR} price per sq ft: ${price_cut:,.2f}")
    print(f"Metro median growth {START_YEAR}-{END_YEAR}: {growth_cut:.1f}%")
    print("\nZIPs per quadrant:")
    print(growth["quadrant"].value_counts().to_string())

    top = growth[growth["quadrant"] == "Lower-cost, fast-rising"].sort_values(
        "pct_growth", ascending=False
    )
    print("\nLower-cost, fast-rising ZIPs (top 10):")
    print(top[["zip", "county_name", f"price_per_sqft_{START_YEAR}",
               f"price_per_sqft_{END_YEAR}", "pct_growth"]].head(10).to_string(index=False))
    print("\nZIP trend files saved to S3 for Tableau!")


if __name__ == "__main__":
    make_zip_trends()
