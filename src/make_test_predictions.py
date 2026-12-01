"""
Create a predictions file for Tableau.

Loads the final model (Baseline Gradient Boosting) and the combined dataset
from S3, predicts prices for the October-December 2024 test period, and saves
actual vs. predicted prices back to S3 as:

    data/processed/nc_test_predictions.csv

Run from the repo root (needs AWS access, like the other scripts):
    python3 src/make_test_predictions.py
"""
import pandas as pd

from s3_utils import read_csv, write_csv, load_model


# Charlotte metro counties in NC (FIPS codes)
CHARLOTTE_COUNTIES = {
    "37119", "37025", "37071", "37179", "37097",
    "37109", "37159", "37045", "37167"
}


def format_fips(series):
    # Convert county FIPS values into five-digit strings
    return (
        pd.to_numeric(series, errors="coerce")
        .astype("Int64")
        .astype("string")
        .str.zfill(5)
    )


def price_band(price):
    # Group homes into price ranges for coloring and filtering in Tableau
    if price < 200_000:
        return "1. Under $200K"
    if price < 400_000:
        return "2. $200K-$400K"
    if price < 700_000:
        return "3. $400K-$700K"
    return "4. $700K+"


def make_test_predictions():
    # Load the final model and its features from S3
    model = load_model("models/nc_baseline_gboost.pkl")
    features = load_model("models/nc_baseline_features.pkl")

    # Load the combined dataset from S3
    df = read_csv(
        "data/processed/nc_housing_combined_2024.csv",
        parse_dates=["last_sold_date"],
        low_memory=False
    )

    # Use the same testing period as train_nc_combined_models.py
    test_df = df[df["last_sold_date"] >= "2024-10-01"].copy()

    if test_df.empty:
        raise ValueError("Testing dataset is empty.")

    print("Testing properties:", len(test_df))

    # Predict prices
    test_df["predicted_price"] = model.predict(test_df[features])
    test_df["actual_price"] = test_df["last_sold_price"]

    # Error columns (positive error = model guessed too high)
    test_df["error"] = test_df["predicted_price"] - test_df["actual_price"]
    test_df["abs_error"] = test_df["error"].abs()
    test_df["pct_error"] = test_df["error"] / test_df["actual_price"] * 100
    test_df["price_band"] = test_df["actual_price"].apply(price_band)

    # County names from the Census file, plus a Charlotte metro flag
    test_df["county_fips"] = format_fips(test_df["county_fips"])
    try:
        census = read_csv("data/raw/census_housing_2024.csv")
        census["county_fips"] = format_fips(census["county_fips"])
        names = census[["county_fips", "county_name"]].drop_duplicates("county_fips")
        names["county_name"] = names["county_name"].str.replace(
            ", North Carolina", "", regex=False
        )
        test_df = test_df.merge(names, on="county_fips", how="left")
    except Exception as e:
        print("County names not added:", e)
        test_df["county_name"] = test_df["county_fips"]

    test_df["charlotte_metro"] = test_df["county_fips"].isin(CHARLOTTE_COUNTIES)

    columns = [
        "id", "county_fips", "county_name", "charlotte_metro", "last_sold_date",
        "beds", "baths", "sqft", "lot_sqft", "year_built", "lat", "lng",
        "actual_price", "predicted_price", "error", "abs_error", "pct_error",
        "price_band"
    ]

    output = test_df[columns].copy()

    # Round money and percent columns (keep lat/lng precise for maps)
    money = ["actual_price", "predicted_price", "error", "abs_error", "pct_error"]
    output[money] = output[money].round(2)

    write_csv(output, "data/processed/nc_test_predictions.csv")

    print(f"Mean absolute error: ${output['abs_error'].mean():,.2f}")
    print("Predictions saved to S3 for Tableau!")


if __name__ == "__main__":
    make_test_predictions()
