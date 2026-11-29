
# Housing Value Prediction Tool

## Project Overview

The goal of this project is to predict residential property prices in North Carolina using machine learning models. The project combines individual housing data with regional and economic data to understand and explore the factors associated with house sale prices.

We use Linear Regression, Random Forest, and Histogram-based Gradient Boosting models to compare performance.

The final selected model is Baseline Gradient Boosting, which uses individual property characteristics and geographic location.

AWS S3 is used to store raw datasets, processed datasets, trained models, feature lists, and model evaluation results. This allows authorized team members to access the same project resources without storing large files in GitHub.

**Project Status:** Data collection, cleaning, processing, model training, evaluation, and S3 integration for the main prediction workflow have been completed. Application development and visualizations are in progress.

## Data Sources

1. North Carolina Housing Dataset: Property characteristics, including bedrooms, bathrooms, square footage, year built, location, and historical sale prices.
2. U.S. Census Bureau: County-level median income, population, rent, and housing units.
3. Federal Housing Finance Agency (FHFA): County-level House Price Index and annual housing price changes.
4. Federal Reserve Economic Data (FRED): Historical 30-year mortgage interest rates.

## Installation Requirements

- Python 3.11 or later, using a version compatible with the pinned dependencies
- pandas
- numpy
- scikit-learn
- requests
- openpyxl
- joblib
- boto3
- Authorized AWS S3 access

## Setup

Clone the repository:

```bash
git clone https://github.com/ahassa17-cmyk/DTSC-3601-2-Project.git
cd DTSC-3601-2-Project
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## AWS S3 Configuration

The project uses the following S3 bucket:

- Bucket: dtsc-3601-2-housing-prediction
- Region: us-east-1

Team members must configure their own authorized AWS credentials before running the project.

AWS credentials must not be hardcoded into Python scripts or committed to GitHub.

The bucket name and region can also be configured using environment variables:

```bash
export S3_BUCKET_NAME="dtsc-3601-2-housing-prediction"
export AWS_DEFAULT_REGION="us-east-1"
```

The `src/s3_utils.py` module handles communication with S3, including reading datasets, uploading files, and saving and loading trained models.

## S3 Storage Structure

```text
data/
    raw/
        nc_housing.csv
        census_housing_2024.csv
        hpi_at_county.xlsx
        fhfa_county_2024.csv
        fred_mortgage_rates.csv

    processed/
        housing_combined_2024.csv
        nc_housing_cleaned.csv
        nc_housing_combined_2024.csv
        nc_model_comparison.csv

models/
    nc_baseline_gboost.pkl
    nc_baseline_features.pkl
```

Additional model files are generated in S3 when the training scripts are executed.

## Getting Started

The processed datasets and final trained model are already stored in S3.

To run the prediction demonstration:

```bash
python3 bin/run_demo.py
```

The demonstration retrieves the final trained model, feature list, and combined dataset directly from S3.

It evaluates the model using the original testing period and displays an example predicted property price and actual recorded price.

Retraining is not required to run the demonstration.

## Model Training

To retrain and evaluate all six models:

```bash
python3 src/train_nc_combined_models.py
```

The script trains and evaluates:

1. Baseline Linear Regression
2. Baseline Random Forest
3. Enhanced Linear Regression
4. Enhanced Random Forest
5. Baseline Gradient Boosting
6. Enhanced Gradient Boosting

The baseline models use property characteristics and geographic location.

The enhanced models include additional economic information from Census, FHFA, and FRED.

The dataset contains 135,652 North Carolina property sales from 2024.

- Training period: January–September 2024
- Training records: 102,132
- Testing period: October–December 2024
- Testing records: 33,520

Missing feature values are handled using median imputation fitted on the training data.

Trained models and evaluation results are saved directly to S3.

## Model Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline Linear Regression | $151,694.27 | $287,754.71 | 0.4263 |
| Baseline Random Forest | $88,778.89 | $216,327.34 | 0.6758 |
| Enhanced Linear Regression | $142,806.14 | $277,636.55 | 0.4660 |
| Enhanced Random Forest | $87,964.88 | $214,432.34 | 0.6814 |
| Baseline Gradient Boosting | $88,348.13 | $203,681.90 | 0.7126 |
| Enhanced Gradient Boosting | $88,352.02 | $204,246.52 | 0.7110 |

## Final Model Selection

Baseline Gradient Boosting was selected as the final model because it achieved the highest R² score and lowest RMSE among the six evaluated models.

Although Enhanced Random Forest achieved a slightly lower MAE, Baseline Gradient Boosting performed better overall in terms of RMSE and R².

The final model uses seven features:

- Bedrooms
- Bathrooms
- Square footage
- Lot square footage
- Year built
- Latitude
- Longitude

The final model does not require external economic information to generate predictions, simplifying application development.

## Current Limitations

Some annual economic features used by the enhanced models may contain information that was not available at the time of individual property sales.

Therefore, the enhanced model results represent retrospective analysis rather than a fully leakage-free future-price forecast.

The selected baseline model avoids this specific issue by excluding economic features.

The testing dataset was also used to compare and select models. An independent future dataset would be needed to establish additional out-of-sample predictive performance.

The prediction tool provides estimated property values rather than professional property appraisals.

## Repository Structure

```text
DTSC-3601-2-Project/
    README.md
    LICENSE
    requirements.txt
    src/
    bin/
    docs/
    data/
```

- `src/`: Data collection, cleaning, merging, training, and S3 utility scripts.
- `bin/`: Prediction demonstration.
- `docs/`: Additional project documentation.
- `data/`: Small example datasets retained in the repository.

Large datasets and trained models are stored in AWS S3 rather than GitHub.

## Documentation

For explanations of the main scripts, data processing steps, model training, and evaluation methods, see [Code Documentation](docs/functions.md).

## License

This project carries an MIT license.

## Contact

For further information or questions about this project, please contact:

Happy Crabs Group

- Gabriel Tewell
- Medha Modini
- Assmaa Hassan
