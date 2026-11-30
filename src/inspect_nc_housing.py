
from s3_utils import read_csv


# S3 key for the raw housing dataset
file_path = "data/raw/nc_housing.csv"

# Load the dataset from S3
df = read_csv(file_path, low_memory=False)

print("First five rows:")
print(df.head().to_string())

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum().to_string())
