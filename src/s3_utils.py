
import boto3
import pandas as pd
import joblib
import io
import os


BUCKET_NAME = os.getenv(
    "S3_BUCKET_NAME",
    "dtsc-3601-2-housing-prediction"
)

REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

s3 = boto3.client("s3", region_name=REGION)


# Read a CSV file from S3
def read_csv(key, **kwargs):
    response = s3.get_object(
        Bucket=BUCKET_NAME,
        Key=key
    )

    with response["Body"] as body:
        return pd.read_csv(
            io.BytesIO(body.read()),
            **kwargs
        )


# Save a DataFrame as a CSV file in S3
def write_csv(df, key):
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)

    s3.put_object(
        Bucket=BUCKET_NAME,
        Key=key,
        Body=buffer.getvalue().encode("utf-8"),
        ContentType="text/csv"
    )

    print(f"Saved to S3: {key}")


# Upload an existing local file to S3
def upload_file(local_path, key):
    s3.upload_file(local_path, BUCKET_NAME, key)

    print(f"Uploaded to S3: {key}")


# Save a trained model or feature list to S3
def save_model(model, key):
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)

    s3.upload_fileobj(buffer, BUCKET_NAME, key)

    print(f"Model saved to S3: {key}")


# Load a trusted trained model or feature list from S3
def load_model(key):
    response = s3.get_object(
        Bucket=BUCKET_NAME,
        Key=key
    )

    with response["Body"] as body:
        return joblib.load(
            io.BytesIO(body.read())
        )
# Read an Excel file from S3
def read_excel(key, **kwargs):
    response = s3.get_object(
        Bucket=BUCKET_NAME,
        Key=key
    )

    with response["Body"] as body:
        return pd.read_excel(
            io.BytesIO(body.read()),
            **kwargs
        )