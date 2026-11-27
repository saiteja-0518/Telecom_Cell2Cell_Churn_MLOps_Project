import os
import numpy as np
import pandas as pd
import yaml


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


def add_telecom_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if {"MonthlyRevenue", "MonthlyMinutes"}.issubset(df.columns):
        df["RevenuePerMinute"] = np.where(
            df["MonthlyMinutes"] > 0,
            df["MonthlyRevenue"] / (df["MonthlyMinutes"] + 1.0),
            0.0,
        )
    if {"DroppedCalls", "BlockedCalls", "OutboundCalls", "InboundCalls"}.issubset(df.columns):
        total_calls = df["OutboundCalls"] + df["InboundCalls"]
        df["DroppedBlockedRatio"] = np.where(
            total_calls > 0,
            (df["DroppedCalls"] + df["BlockedCalls"]) / (total_calls + 1.0),
            0.0,
        )
    if {"TotalRecurringCharge", "MonthlyRevenue"}.issubset(df.columns):
        df["RecurringChargeShare"] = np.where(
            df["MonthlyRevenue"] > 0,
            df["TotalRecurringCharge"] / (df["MonthlyRevenue"] + 1.0),
            0.0,
        )
    return df


def main():
    params = load_params()
    processed_dir = params["data"]["processed_dir"]
    target_col = params["data"]["target_col"]

    train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"))

    X_train = add_telecom_features(train_df.drop(columns=[target_col]))
    y_train = train_df[target_col]
    X_test = add_telecom_features(test_df.drop(columns=[target_col]))
    y_test = test_df[target_col]

    X_train.to_csv(os.path.join(processed_dir, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(processed_dir, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(processed_dir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(processed_dir, "y_test.csv"), index=False)
    print(f"Feature engineering complete: X_train={X_train.shape}, X_test={X_test.shape}")


if __name__ == "__main__":
    main()