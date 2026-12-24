import importlib
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

features = importlib.import_module("04_feature_extraction")

feature_columns = [
    "RMS",
    "Peak",
    "Minimum Moving RMS",
    "Maximum Moving RMS",
    "D5 Relative",
    "D4 Relative",
    "D3 Relative",
    "D2 Relative",
    "D1 Relative"
]


def split_indices(combined_df):
    indices = np.arange(len(combined_df))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=combined_df["SNR"].astype(str) + "_" + combined_df["Class"]
    )

    # DWT model
    return train_idx, test_idx


def get_model(data, train_idx, path):
    """Load a saved .joblib model if present, otherwise train as in the notebook."""
    if os.path.exists(path):
        return joblib.load(path)
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(data[feature_columns].iloc[train_idx], data["Class"].iloc[train_idx])
    return model
