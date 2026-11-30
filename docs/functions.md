
# Code Documentation

## Housing Value Prediction Tool

This document explains the main Python scripts used in the North Carolina Housing Value Prediction Tool.

The project uses AWS S3 to store and retrieve datasets, trained models, feature lists, and evaluation results.

## 1. AWS S3 Utilities

### `src/s3_utils.py`

Provides reusable functions for interacting with AWS S3.

- `read_csv(key, **kwargs)`: Reads a CSV dataset from S3 and returns a pandas DataFrame.
- `read_excel(key, **kwargs)`: Reads an Excel dataset from S3.
- `write_csv(df, key)`: Saves a pandas DataFrame as a CSV file in S3.
- `upload_file(local_path, key)`: Uploads an existing local file to S3.
- `save_model(model, key)`: Saves a trained model or feature list to S3 using joblib.
- `load_model(key)`: Retrieves a trusted trained model or feature list from S3.

AWS credentials are obtained through the AWS credential configuration rather than being stored in the source code.

## 2. Data Collection

### `src/collect_census.py`

Collects county-level housing and demographic information from the U.S. Census Bureau API.

The collected features include median home value, median household income, population, median rent, and housing units.

Requires the `CENSUS_API_KEY` environment variable when collecting new data.

**S3 Output:** `data/raw/census_housing_2024.csv`

### `src/collect_fred.py`

Retrieves historical 30-year fixed mortgage interest rates from the Federal Reserve Economic Data (FRED) API.

The mortgage rates provide information about borrowing conditions in the housing market.

Requires the `FRED_API_KEY` environment variable when collecting new data.

**S3 Output:** `data/raw/fred_mortgage_rates.csv`

### `src/collect_fhfa.py`

Processes county-level House Price Index data from the Federal Housing Finance Agency.

It extracts county FIPS codes, House Price Index values, and annual price changes for 2024.

**S3 Input:** `data/raw/hpi_at_county.xlsx`

**S3 Output:** `data/raw/fhfa_county_2024.csv`

## 3. Data Preprocessing

### `src/inspect_nc_housing.py`

Retrieves the original North Carolina housing dataset from S3 and displays its first five rows, column names, dimensions, and missing values.

**S3 Input:** `data/raw/nc_housing.csv`

### `src/clean_nc_housing.py`

Cleans the original North Carolina property dataset.

The script:

- Filters for single-family homes in North Carolina.
- Keeps residential sales from January 2020 through October 26, 2026.
- Removes records missing essential information.
- Filters out clearly unrealistic property values.
- Preserves county identifiers for merging.

**S3 Input:** `data/raw/nc_housing.csv`

**S3 Output:** `data/processed/nc_housing_cleaned.csv`

### `src/combined_data.py`

Combines county-level Census, FHFA, and FRED information for the initial county-level modeling experiments.

**S3 Output:** `data/processed/housing_combined_2024.csv`

### `src/combined_nc_data.py`

Combines the North Carolina housing dataset with Census, FHFA, and FRED information.

The script:

- Selects properties sold during 2024.
- Standardizes county FIPS codes.
- Merges county-level Census information.
- Merges county-level FHFA housing price information.
- Matches each property sale to the latest mortgage rate observation on or before the sale date.

**S3 Output:** `data/processed/nc_housing_combined_2024.csv`

### `src/check_nc_combined.py`

Retrieves and validates the combined dataset from S3.

The script displays:

- Total property records.
- Missing values.
- Duplicate property IDs.
- Sale price statistics.
- Sale date range.

The current combined dataset contains 135,652 property records and no duplicate property IDs.

## 4. Model Training

### `src/train_models.py`

Trains Linear Regression and Random Forest models using county-level housing and demographic information.

This script represents an earlier modeling experiment.

### `src/train_nc_models.py`

Trains Linear Regression and Random Forest models using individual North Carolina property characteristics.

The script uses property sales before January 2025 for training and later sales for testing.

The trained models and feature list are saved to S3 when the script is executed.

### `src/train_nc_combined_models.py`

Trains and evaluates six machine learning models:

1. Baseline Linear Regression
2. Baseline Random Forest
3. Enhanced Linear Regression
4. Enhanced Random Forest
5. Baseline Gradient Boosting
6. Enhanced Gradient Boosting

The baseline models use individual property characteristics and geographic location.

The enhanced models also include economic information from Census, FHFA, and FRED.

The script uses January–September 2024 property sales for training and October–December 2024 sales for testing.

Missing feature values are handled with median imputation fitted on the training data.

**S3 Outputs:**

- `models/nc_baseline_linear.pkl`
- `models/nc_baseline_forest.pkl`
- `models/nc_enhanced_linear.pkl`
- `models/nc_enhanced_forest.pkl`
- `models/nc_baseline_gboost.pkl`
- `models/nc_enhanced_gboost.pkl`
- `models/nc_baseline_features.pkl`
- `models/nc_enhanced_features.pkl`
- `data/processed/nc_model_comparison.csv`

## 5. Final Model

Baseline Histogram-based Gradient Boosting was selected as the final prediction model.

Gradient Boosting builds decision trees sequentially, with each new tree improving upon the predictions of the previous ensemble.

The final model uses:

- beds
- baths
- sqft
- lot_sqft
- year_built
- lat
- lng

The final trained model and feature list are available in S3:

- `models/nc_baseline_gboost.pkl`
- `models/nc_baseline_features.pkl`

The trained pipeline includes median imputation and the Gradient Boosting model.

## 6. Demonstration

### `bin/run_demo.py`

Demonstrates the final trained prediction model.

The script:

- Loads the trained Baseline Gradient Boosting model from S3.
- Loads the corresponding feature list from S3.
- Retrieves the combined housing dataset from S3.
- Selects the original October–December 2024 testing period.
- Generates predictions without retraining.
- Calculates MAE, RMSE, and R².
- Displays an example predicted price and actual recorded price.

**Run with:**

```bash
python3 bin/run_demo.py
```

Authorized AWS access is required.

Census and FRED API keys are not required to run the demonstration.

## 7. Model Evaluation

The project uses three evaluation metrics:

**Mean Absolute Error (MAE):** Measures the average absolute difference between predicted and actual sale prices.

**Root Mean Squared Error (RMSE):** Measures prediction error while assigning greater weight to larger mistakes.

**R² Score:** Measures model performance relative to predicting the mean target value.

The final Baseline Gradient Boosting model achieved:

- MAE: $88,348.13
- RMSE: $203,681.90
- R²: 0.7126

Enhanced Random Forest achieved the lowest MAE, while Baseline Gradient Boosting achieved the lowest RMSE and highest R².

## 8. Current Limitations

Some annual economic features may contain information that was not available at the time of individual property sales.

The enhanced model results therefore represent retrospective analysis rather than a fully leakage-free future-price forecast.

The selected baseline model excludes these economic features.

The original testing dataset was used for model comparison and selection. Further evaluation using an independent future dataset would provide a stronger assessment of predictive performance.

The demonstration verifies the functionality and reproducibility of the existing trained model rather than providing an independent evaluation.

## 9. AWS Security and Reproducibility

AWS credentials must not be included in source code or committed to GitHub.

Each team member should use their own authorized AWS credentials with appropriate permissions.

The S3 bucket should remain private.

The Python dependency versions should match the environment used to train and save the final model.

Only trusted joblib model files should be loaded.
