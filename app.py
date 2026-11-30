"""
Housing Value Prediction Tool - Streamlit app
Happy Crabs group: Gabriel Tewell, Medha Modini, Assmaa Hassan

Place this file in the repo root (next to README.md) and run:
    streamlit run app.py

How it works:
  1. The user enters an address and the home's details.
  2. The address is geocoded with the free U.S. Census Geocoder API
     (no key needed), which returns lat/lng and the county.
  3. The final model, Baseline Gradient Boosting, is loaded from AWS S3
     through src/s3_utils.py and predicts the sale price.
  4. Optionally, the app also compares the Random Forest and Enhanced
     Gradient Boosting models. The enhanced models need county economic data,
     which is read from the Census / FHFA / FRED files in S3.

AWS access:
  - Locally: use your normal AWS credentials (aws configure, or the
    AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY environment variables).
  - Streamlit Cloud: put them in the app's Settings -> Secrets (see bottom of file).
"""
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="NC Housing Value Predictor", page_icon="🏠", layout="centered")

# ---------------------------------------------------------------------------
# AWS credentials from Streamlit Secrets -> environment variables.
# This must happen BEFORE s3_utils is imported, because s3_utils creates the
# boto3 client when it is imported. Locally, without a secrets file, this is
# skipped and boto3 uses your normal AWS configuration.
# ---------------------------------------------------------------------------
try:
    for _name in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
                  "AWS_DEFAULT_REGION", "S3_BUCKET_NAME"]:
        if _name in st.secrets:
            os.environ[_name] = str(st.secrets[_name])
except Exception:  # no secrets file
    pass

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repo root, like bin/run_demo.py
from src.s3_utils import BUCKET_NAME, load_model as s3_load_model, read_csv as s3_read_csv  # noqa: E402

# ---------------------------------------------------------------------------
# Models and features (names match src/train_nc_combined_models.py)
# ---------------------------------------------------------------------------
FINAL_MODEL = ("Baseline Gradient Boosting (final model)",
               "models/nc_baseline_gboost.pkl", "models/nc_baseline_features.pkl")
COMPARISON_MODELS = [
    ("Baseline Random Forest", "models/nc_baseline_forest.pkl", "models/nc_baseline_features.pkl"),
    ("Enhanced Random Forest", "models/nc_enhanced_forest.pkl", "models/nc_enhanced_features.pkl"),
    ("Enhanced Gradient Boosting", "models/nc_enhanced_gboost.pkl", "models/nc_enhanced_features.pkl"),
]

BASELINE_FEATURES = ["beds", "baths", "sqft", "lot_sqft", "year_built", "lat", "lng"]
COUNTY_FEATURES = ["median_income", "population", "median_rent", "housing_units",
                   "annual_price_change", "house_price_index"]

SAMPLE_DATA = Path(__file__).resolve().parent / "data" / "processed" / "nc_housing_sample.csv"
GEOCODER_URL = "https://geocoding.geo.census.gov/geocoder/geographies/onelineaddress"

# Charlotte metro counties in NC (FIPS codes)
CHARLOTTE_COUNTIES = {"37119", "37025", "37071", "37179", "37097", "37109", "37159", "37045", "37167"}


def format_fips(series: pd.Series) -> pd.Series:
    """Five-digit county FIPS strings, same as combined_nc_data.py."""
    return pd.to_numeric(series, errors="coerce").astype("Int64").astype("string").str.zfill(5)


# ---------------------------------------------------------------------------
# Loading from S3 (cached so each file is downloaded once per app start)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model from S3...")
def load_s3_model(model_key: str, features_key: str):
    """Returns (model, features). Raises if the files can't be read from S3."""
    return s3_load_model(model_key), s3_load_model(features_key)


@st.cache_resource(show_spinner="Training backup demo model...")
def load_backup_model():
    """Used only if S3 can't be reached: a Gradient Boosting model with the final
    model's settings, trained on the 500-row sample in the repo."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    sample = pd.read_csv(SAMPLE_DATA)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, max_depth=10,
                                                min_samples_leaf=20, l2_regularization=1.0,
                                                early_stopping=False, random_state=42)),
    ])
    model.fit(sample[BASELINE_FEATURES], sample["last_sold_price"])
    return model, BASELINE_FEATURES


@st.cache_data(show_spinner="Loading county data from S3...")
def load_county_data() -> tuple[pd.DataFrame, float]:
    """County Census + FHFA values and the latest 2024 mortgage rate, from the raw
    S3 files that combined_nc_data.py merges. Only needed for the enhanced models."""
    census = s3_read_csv("data/raw/census_housing_2024.csv")
    fhfa = s3_read_csv("data/raw/fhfa_county_2024.csv")
    fred = s3_read_csv("data/raw/fred_mortgage_rates.csv", parse_dates=["date"])

    for df in (census, fhfa):
        df["county_fips"] = format_fips(df["county_fips"])

    county = (
        census[["county_fips", "median_income", "population", "median_rent", "housing_units"]]
        .drop_duplicates("county_fips")
        .merge(fhfa[["county_fips", "annual_price_change", "house_price_index"]]
               .drop_duplicates("county_fips"), on="county_fips", how="left")
    )
    fred_2024 = fred[fred["date"].dt.year == 2024].sort_values("date")
    latest_rate = float(fred_2024["mortgage_rate"].dropna().iloc[-1])
    return county, latest_rate


# ---------------------------------------------------------------------------
# Address lookup (free Census Geocoder, no key)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=24 * 3600)
def geocode_address(address: str) -> dict | None:
    params = {"address": address, "benchmark": "Public_AR_Current",
              "vintage": "Current_Current", "layers": "Counties", "format": "json"}
    resp = requests.get(GEOCODER_URL, params=params, timeout=20)
    resp.raise_for_status()
    matches = resp.json().get("result", {}).get("addressMatches", [])
    if not matches:
        return None
    m = matches[0]
    county = m["geographies"]["Counties"][0]
    return {
        "matched_address": m["matchedAddress"],
        "lat": float(m["coordinates"]["y"]),
        "lng": float(m["coordinates"]["x"]),
        "county_fips": county["STATE"] + county["COUNTY"],
        "county_name": county["NAME"],
    }


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("🏠 NC Housing Value Predictor")
st.write(
    "Enter a Charlotte-area address and a few details about the home. The app estimates "
    "its sale price with our final Baseline Gradient Boosting model, trained on 135,652 "
    "North Carolina home sales from 2024."
)

# Load the final model from S3, or fall back to the backup model
try:
    final_model, final_features = load_s3_model(FINAL_MODEL[1], FINAL_MODEL[2])
    using_backup = False
except Exception as e:
    final_model, final_features = load_backup_model()
    using_backup = True
    st.warning(
        f"Couldn't load the trained model from S3 bucket `{BUCKET_NAME}`, so a backup model "
        "trained on the 500-row sample is being used. Check your AWS credentials.\n\n"
        f"Error: `{type(e).__name__}: {e}`"
    )

with st.form("predict_form"):
    address = st.text_input("Address", placeholder="e.g. 9201 University City Blvd, Charlotte, NC 28223")

    c1, c2, c3 = st.columns(3)
    beds = c1.number_input("Bedrooms", min_value=1, max_value=10, value=3, step=1)
    baths = c2.number_input("Bathrooms", min_value=1.0, max_value=10.0, value=2.5, step=0.5)
    year_built = c3.number_input("Year built", min_value=1850, max_value=2026, value=2005, step=1)

    c4, c5 = st.columns(2)
    sqft = c4.number_input("Living area (sq ft)", min_value=300, max_value=15000, value=2000, step=50)
    lot_sqft = c5.number_input("Lot size (sq ft)", min_value=500, max_value=5_000_000, value=10000, step=500)

    compare = st.checkbox(
        "Also compare with the Random Forest and Enhanced Gradient Boosting models",
        disabled=using_backup,
        help="Loads more models from S3. The Random Forest files are large, so the first run can take a while.",
    )

    submitted = st.form_submit_button("Estimate value", type="primary")

if submitted:
    if not address.strip():
        st.warning("Please enter an address.")
        st.stop()

    with st.spinner("Looking up the address..."):
        try:
            geo = geocode_address(address.strip())
        except requests.RequestException as e:
            st.error(f"The address lookup service didn't respond. Please try again. ({e})")
            st.stop()

    if geo is None:
        st.error("Couldn't find that address. Try including the city, state and ZIP code.")
        st.stop()
    if not geo["county_fips"].startswith("37"):
        st.error(f"That address is in {geo['county_name']}, outside North Carolina. "
                 "The model was trained on NC sales only.")
        st.stop()
    if geo["county_fips"] not in CHARLOTTE_COUNTIES:
        st.warning(f"{geo['county_name']} isn't in the Charlotte metro area, "
                   "but it's in NC, so here's an estimate anyway.")

    house = {"beds": beds, "baths": baths, "sqft": sqft, "lot_sqft": lot_sqft,
             "year_built": year_built, "lat": geo["lat"], "lng": geo["lng"]}

    # ---- Final model ----
    X_final = pd.DataFrame([house])[final_features]
    final_price = float(final_model.predict(X_final)[0])

    st.success(f"Matched address: **{geo['matched_address']}** ({geo['county_name']})")
    st.metric("Estimated sale price", f"${final_price:,.0f}")
    st.caption("Baseline Gradient Boosting" + (" (backup model, sample data)" if using_backup else "")
               + " · Test-period MAE ≈ $88,000, R² 0.71")

    # ---- Optional comparison ----
    if compare and not using_backup:
        rows = [{"Model": FINAL_MODEL[0], "Estimated price": f"${final_price:,.0f}"}]
        county_row = None
        for name, model_key, features_key in COMPARISON_MODELS:
            try:
                model, features = load_s3_model(model_key, features_key)
                row = dict(house)
                if any(f in features for f in COUNTY_FEATURES):
                    if county_row is None:
                        county_df, latest_rate = load_county_data()
                        match = county_df[county_df["county_fips"] == geo["county_fips"]]
                        county_row = match[COUNTY_FEATURES].iloc[0].to_dict() if not match.empty else {}
                        county_row["mortgage_rate"] = latest_rate
                    row.update(county_row)
                X = pd.DataFrame([row]).reindex(columns=features)  # missing values -> imputer
                rows.append({"Model": name, "Estimated price": f"${float(model.predict(X)[0]):,.0f}"})
            except Exception as e:
                rows.append({"Model": name, "Estimated price": f"Not available ({type(e).__name__})"})
        st.subheader("Model comparison")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Enhanced models also use county Census/FHFA data and the latest 2024 mortgage rate.")

    st.map(pd.DataFrame({"lat": [geo["lat"]], "lon": [geo["lng"]]}), zoom=13)

    with st.expander("See the inputs the final model used"):
        st.dataframe(X_final.T.rename(columns={0: "value"}), width="stretch")

    st.caption("This is an estimate based on 2024 sales, not a professional appraisal "
               "(see Current Limitations in the README).")

# ---------------------------------------------------------------------------
# Streamlit Cloud secrets (Settings -> Secrets), using your own AWS keys:
#
#   AWS_ACCESS_KEY_ID = "..."
#   AWS_SECRET_ACCESS_KEY = "..."
#   AWS_DEFAULT_REGION = "us-east-1"
#
# Never put real keys in this file or commit them to GitHub.
# ---------------------------------------------------------------------------
