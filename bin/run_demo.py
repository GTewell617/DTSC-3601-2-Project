
import sys
from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# Find the project folder
project_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_dir))

from src.s3_utils import read_csv, load_model


# Load the final trained model from S3
model = load_model(
    "models/nc_baseline_gboost.pkl"
)

# Load the model features from S3
features = load_model(
    "models/nc_baseline_features.pkl"
)

# Load the combined dataset from S3
df = read_csv(
    "data/processed/nc_housing_combined_2024.csv",
    parse_dates=["last_sold_date"],
    low_memory=False
)

# Sort sales by date
df = df.sort_values("last_sold_date")

# Use the original testing period
test_df = df[
    df["last_sold_date"] >= "2024-10-01"
].copy()

if test_df.empty:
    raise ValueError("Testing dataset is empty.")

X_test = test_df[features]
y_test = test_df["last_sold_price"]

# Generate predictions using the trained model
predictions = model.predict(X_test)

# Evaluate the model
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("North Carolina Housing Prediction Demo")
print("Model: Baseline Gradient Boosting")
print("Testing records:", len(X_test))

print(f"\nMean Absolute Error: ${mae:,.2f}")
print(f"Root Mean Squared Error: ${rmse:,.2f}")
print(f"R² Score: {r2:.4f}")

# Show an example prediction
print("\nExample property features:")
print(X_test.iloc[0].to_string())

print(f"\nExample predicted price: ${predictions[0]:,.2f}")
print(f"Actual recorded price: ${y_test.iloc[0]:,.2f}")
