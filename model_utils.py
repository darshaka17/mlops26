"""Shared data loading, feature preparation and regression pipeline."""

from __future__ import annotations

import io
import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BUCKET = "mlops26-course-bucket"
KEY = "prepared/listings.csv"
ENDPOINT = "https://storage.yandexcloud.net"
NUMERIC = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC + CATEGORICAL


def read_s3_csv(bucket: str = BUCKET, key: str = KEY, client=None) -> pd.DataFrame:
    """Read directly from S3; boto3 obtains credentials from the environment."""
    if client is None:
        client = boto3.client("s3", endpoint_url=os.getenv("S3_ENDPOINT_URL", ENDPOINT))
    data = client.get_object(Bucket=bucket, Key=key)["Body"].read()
    return pd.read_csv(io.BytesIO(data))


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the schema and remove invalid targets and exact duplicate rows."""
    needed = set(FEATURES + ["price", "listing_id"])
    missing = needed - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    result = data.drop_duplicates().copy()
    result["price"] = pd.to_numeric(result["price"], errors="coerce")
    result = result.loc[result["price"].notna() & (result["price"] > 0)].copy()
    if result.empty:
        raise ValueError("No valid positive prices")
    return result


def split_data(data: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Keep every snapshot of a listing entirely in one split."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(data, groups=data["listing_id"]))
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    return train[FEATURES], test[FEATURES], train["price"], test["price"]


def make_pipeline(max_iter: int = 150, max_leaf_nodes: int = 31) -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median"))])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([
        ("preprocess", preprocessing),
        ("model", HistGradientBoostingRegressor(max_iter=max_iter, max_leaf_nodes=max_leaf_nodes, random_state=42)),
    ])


def evaluate(model: Pipeline, features: pd.DataFrame, truth: pd.Series) -> dict[str, float]:
    prediction = model.predict(features)
    return {
        "mae": float(mean_absolute_error(truth, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(truth, prediction))),
        "r2": float(r2_score(truth, prediction)),
    }


def save_model(model: Pipeline, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(model, handle)


def load_model(path: str | Path) -> Pipeline:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)
