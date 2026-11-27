import os
import numpy as np
import pandas as pd
import pytest
import yaml
from src.feature_engineering import add_telecom_features


def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)


def test_raw_dataset_exists_and_has_target():
    params = load_params()
    raw_path = params["data"]["raw_path"]
    target_col = params["data"]["target_col"]

    assert os.path.exists(raw_path), f"Raw dataset missing at {raw_path}"
    df = pd.read_csv(raw_path)
    assert len(df) > 1000, "Raw dataset unexpectedly small"
    assert target_col in df.columns, f"Target column '{target_col}' missing from raw dataset"
    assert set(df[target_col].dropna().unique()).issubset({"Yes", "No"})


def test_processed_splits_exist_and_stratified():
    params = load_params()
    processed_dir = params["data"]["processed_dir"]
    expected_files = ["train.csv", "test.csv", "X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]

    for fname in expected_files:
        fpath = os.path.join(processed_dir, fname)
        assert os.path.exists(fpath), f"Processed file missing: {fpath}"

    X_train = pd.read_csv(os.path.join(processed_dir, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(processed_dir, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(processed_dir, "y_train.csv")).squeeze("columns")
    y_test = pd.read_csv(os.path.join(processed_dir, "y_test.csv")).squeeze("columns")

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert list(X_train.columns) == list(X_test.columns)
    assert set(y_train.unique()).issubset({0, 1})
    assert abs(y_train.mean() - y_test.mean()) < 0.02, "Train/test churn stratification drifted"


def test_add_telecom_features_logic_and_zero_guards():
    sample = pd.DataFrame({
        "MonthlyRevenue": [100.0, 50.0, 0.0],
        "MonthlyMinutes": [499.0, 0.0, 100.0],
        "DroppedCalls": [4.0, 1.0, 0.0],
        "BlockedCalls": [1.0, 1.0, 0.0],
        "OutboundCalls": [15.0, 0.0, 10.0],
        "InboundCalls": [4.0, 0.0, 9.0],
        "TotalRecurringCharge": [60.0, 30.0, 20.0],
    })

    enriched = add_telecom_features(sample)

    for col in ["RevenuePerMinute", "DroppedBlockedRatio", "RecurringChargeShare"]:
        assert col in enriched.columns, f"Missing engineered feature: {col}"
        assert not enriched[col].isna().any(), f"NaN values produced in {col}"
        assert np.isfinite(enriched[col]).all(), f"Infinite values produced in {col}"

    assert enriched.loc[1, "RevenuePerMinute"] == 0.0
    assert enriched.loc[1, "DroppedBlockedRatio"] == 0.0
    assert enriched.loc[2, "RecurringChargeShare"] == 0.0