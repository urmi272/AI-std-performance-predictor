"""
Data loading + preprocessing.

The old version used pd.get_dummies() independently at training and
inference time, which silently breaks the moment a category shows up
in one dataset but not the other. This version builds a reusable
sklearn ColumnTransformer (OneHotEncoder + StandardScaler) that gets
saved *inside* the model pipeline, so preprocessing is always applied
identically wherever the model travels.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET


def load_data(path):
    df = pd.read_csv(path)
    return df


def clean_data(df):
    """Basic cleaning: drop exact duplicates, drop rows missing the target."""
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    return df


def build_preprocessor(numeric_cols=None, categorical_cols=None):
    """Returns an unfitted ColumnTransformer for numeric scaling + one-hot encoding."""
    numeric_cols = numeric_cols or list(NUMERIC_FEATURES.keys())
    categorical_cols = categorical_cols or list(CATEGORICAL_FEATURES.keys())

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    return preprocessor


if __name__ == "__main__":
    df = load_data("data/raw/student_data.csv")
    df = clean_data(df)
    df.to_csv("data/processed/clean_data.csv", index=False)
    print(f"Cleaned data saved: {df.shape[0]} rows, {df.shape[1]} columns")
