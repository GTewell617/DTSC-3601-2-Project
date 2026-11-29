"""
Housing Value Prediction Tool - Streamlit app
Happy Crabs group: Gabriel Tewell, Medha Modini, Assmaa Hassan

Place this file in the repo root (next to README.md) and run:
    streamlit run app.py

How it works:
  1. The user enters an address and the home's details.
  2. The address is geocoded with the free U.S. Census Geocoder API
     (no key needed), which returns lat/lng and the county FIPS code.
  3. County-level Census / FHFA values and the latest mortgage rate are looked
     up from the project's processed data, matching combined_nc_data.py.
     If a Census API key is set (see "API KEY GOES HERE"), the Census values
     are fetched live from the Census ACS API instead.
  4. The Enhanced Random Forest (models/nc_enhanced_forest.pkl, saved by
     src/train_nc_combined_models.py) predicts the sale price.
"""
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# Paths and feature lists (same names and order as train_nc_combined_models.py)
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "nc_enhanced_forest.pkl"
FEATURES_PATH = PROJECT_DIR / "models" / "nc_enhanced_features.pkl"
COMBINED_DATA = PROJECT_DIR / "data" / "processed" / "nc_housing_combined_2024.csv"
SAMPLE_DATA = PROJECT_DIR / "data" / "processed" / "nc_housing_sample.csv"

BASELINE_FEATURES = ["beds", "baths", "sqft", "lot_sqft", "year_built", "lat", "lng"]
ECONOMIC_FEATURES = [
    "median_income", "population", "median_rent", "housing_units",
    "annual_price_change", "house_price_index", "mortgage_rate",
]
ENHANCED_FEATURES = BASELINE_FEATURES + ECONOMIC_FEATURES
COUNTY_FEATURES = ECONOMIC_FEATURES[:-1]  # everything except mortgage_rate

# Charlotte metro counties in NC (FIPS codes)
CHARLOTTE_COUNTIES = {
    "37119": "Mecklenburg", "37025": "Cabarrus", "37071": "Gaston",
    "37179": "Union", "37097": "Iredell", "37109": "Lincoln",
    "37159": "Rowan", "37045": "Cleveland", "37167": "Stanly",
}

GEOCODER_URL = "https://geocoding.geo.census.gov/geocoder/geographies/onelineaddress"
CENSUS_ACS_URL = "https://api.census.gov/data/2024/acs/acs5"

# ===========================================================================
# >>> API KEY GOES HERE <<<
#
# Recommended (safe): create a file .streamlit/secrets.toml in the repo root containing
#     CENSUS_API_KEY = "your-key-here"
# and add .streamlit/secrets.toml to .gitignore. On Streamlit Cloud, paste the
# same line into the app's Settings -> Secrets instead.
#
# Quick local testing only: paste the key between the quotes below.
# Do NOT commit the file to GitHub with a key pasted here.
# ===========================================================================
CENSUS_API_KEY = ""


def get_api_key() -> str:
    """Use the key from secrets.toml, then the CENSUS_API_KEY environment
    variable (what collect_census.py uses), then the value pasted above."""
    import os
    try:
        if "CENSUS_API_KEY" in st.secrets:
            return str(st.secrets["CENSUS_API_KEY"]).strip()
    except Exception:  # no secrets.toml file
        pass
    return os.environ.get("CENSUS_API_KEY", CENSUS_API_KEY).strip()

st.set_page_config(page_title="NC Housing Value Predictor", page_icon="🏠", layout="centered")


# ---------------------------------------------------------------------------
# Loading data and model (cached so they only load once)
# ---------------------------------------------------------------------------
@st.cache_data
def load_reference_data() -> tuple[pd.DataFrame, str]:
    """Use the full combined dataset if it exists locally, otherwise the 500-row sample."""
    if COMBINED_DATA.exists():
        df = pd.read_csv(COMBINED_DATA, parse_dates=["last_sold_date"], low_memory=False)
        source = "full 2024 combined dataset"
    else:
        df = pd.read_csv(SAMPLE_DATA, parse_dates=["last_sold_date"])
        source = "500-row sample dataset"
    df["county_fips"] = (
        pd.to_numeric(df["county_fips"], errors="coerce").astype("Int64").astype("string").str.zfill(5)
    )
    return df, source


@st.cache_resource
def load_model():
    """Load the trained Enhanced Random Forest. If it hasn't been trained yet
    (models/ is gitignored), train a small demo model on the sample, like bin/run_demo.py."""
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
        features = joblib.load(FEATURES_PATH) if FEATURES_PATH.exists() else ENHANCED_FEATURES
        return model, features, False

    sample = pd.read_csv(SAMPLE_DATA)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=100, max_depth=20,
                                        min_samples_leaf=3, random_state=42, n_jobs=-1)),
    ])
    model.fit(sample[ENHANCED_FEATURES], sample["last_sold_price"])
    return model, ENHANCED_FEATURES, True


# ---------------------------------------------------------------------------
# API call: address -> lat, lng, county FIPS
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=24 * 3600)
def geocode_address(address: str) -> dict | None:
    params = {
        "address": address,
        "benchmark": "Public_AR_Current",
        "vintage": "Current_Current",
        "layers": "Counties",
        "format": "json",
    }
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


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def fetch_census_county(county_fips: str, api_key: str) -> dict | None:
    """Live county values from the Census ACS API (same variables as collect_census.py)."""
    params = {
        "get": "B19013_001E,B01003_001E,B25058_001E,B25001_001E",
        "for": f"county:{county_fips[2:]}",
        "in": f"state:{county_fips[:2]}",
        "key": api_key,
    }
    resp = requests.get(CENSUS_ACS_URL, params=params, timeout=20, allow_redirects=False)
    resp.raise_for_status()
    header, values = resp.json()[0], resp.json()[1]
    data = dict(zip(header, values))
    out = {}
    for col, name in [("B19013_001E", "median_income"), ("B01003_001E", "population"),
                      ("B25058_001E", "median_rent"), ("B25001_001E", "housing_units")]:
        v = pd.to_numeric(data.get(col), errors="coerce")
        out[name] = float("nan") if pd.isna(v) or v < 0 else float(v)
    return out


def county_economics(ref: pd.DataFrame, county_fips: str, api_key: str) -> tuple[dict, str]:
    """Census + FHFA values for the county, and the most recent mortgage rate in the data.
    With an API key, the Census values come live from the API; otherwise from the data file."""
    rows = ref[ref["county_fips"] == county_fips]
    values = rows[COUNTY_FEATURES].iloc[0].to_dict() if not rows.empty else {f: None for f in COUNTY_FEATURES}
    values["mortgage_rate"] = ref.sort_values("last_sold_date")["mortgage_rate"].dropna().iloc[-1]

    census_source = "project data file"
    if api_key:
        try:
            values.update(fetch_census_county(county_fips, api_key))
            census_source = "live Census API"
        except Exception:
            census_source = "project data file (Census API request failed - check the key)"
    return values, census_source


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("🏠 NC Housing Value Predictor")
st.write(
    "Enter a Charlotte-area address and a few details about the home. "
    "The app estimates its sale price using our Enhanced Random Forest model, "
    "trained on 2024 NC home sales combined with Census, FHFA and FRED data."
)

ref_df, ref_source = load_reference_data()
model, model_features, is_demo_model = load_model()

if not get_api_key():
    st.caption("No Census API key set, so county Census values come from the project's data file. "
               "Add your key where marked in app.py to use live Census data.")

if is_demo_model:
    st.info(
        "Trained model not found in `models/`, so a demo model trained on the "
        "500-row sample is being used. Run `python3 src/train_nc_combined_models.py` "
        "for the full model."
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

    econ, census_source = county_economics(ref_df, geo["county_fips"], get_api_key())

    row = {
        "beds": beds, "baths": baths, "sqft": sqft, "lot_sqft": lot_sqft,
        "year_built": year_built, "lat": geo["lat"], "lng": geo["lng"], **econ,
    }
    X = pd.DataFrame([row])[model_features]
    prediction = float(model.predict(X)[0])

    # ---- Results ----
    st.success(f"Matched address: **{geo['matched_address']}** ({geo['county_name']})")

    county_sales = ref_df.loc[ref_df["county_fips"] == geo["county_fips"], "last_sold_price"]
    m1, m2 = st.columns(2)
    m1.metric("Estimated sale price", f"${prediction:,.0f}")
    if len(county_sales) >= 5:
        median = county_sales.median()
        m2.metric(f"Median 2024 sale in {geo['county_name']}", f"${median:,.0f}",
                  delta=f"{(prediction - median) / median:+.0%} vs county median")

    st.map(pd.DataFrame({"lat": [geo["lat"]], "lon": [geo["lng"]]}), zoom=13)

    with st.expander("See the inputs the model used"):
        if any(pd.isna(econ[f]) for f in COUNTY_FEATURES):
            st.caption("Some county values weren't in the data, so the model filled them "
                       "with training medians (same imputer used in training).")
        st.dataframe(X.T.rename(columns={0: "value"}), width="stretch")

    st.caption(
        f"Model: {'demo Random Forest (sample data)' if is_demo_model else 'Enhanced Random Forest'} · "
        f"County data: {ref_source}; Census values from {census_source}. This is a retrospective estimate from 2024 data "
        "(see Current Limitations in docs/functions.md), not an appraisal."
    )
