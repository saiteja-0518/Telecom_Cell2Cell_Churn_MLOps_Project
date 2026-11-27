import argparse
import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yaml
from scipy.stats import chisquare, ks_2samp

PROD_LOG_PATH = "data/monitoring/production_logs.csv"


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


def detect_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
    drift_share_threshold: float = 0.3,
) -> dict:
    common_cols = [c for c in reference_df.columns if c in current_df.columns]
    feature_results = {}
    drifted_features = []

    for col in common_cols:
        ref_series = reference_df[col].dropna()
        cur_series = current_df[col].dropna()
        if ref_series.empty or cur_series.empty:
            continue

        if pd.api.types.is_numeric_dtype(ref_series):
            stat, p_val = ks_2samp(ref_series, cur_series)
            drifted = bool(p_val < p_value_threshold)
            ref_mean = float(ref_series.mean())
            prod_mean = float(cur_series.mean())
            feature_results[col] = {
                "type": "numeric",
                "test": "ks_2samp",
                "status": "DRIFT" if drifted else "OK",
                "statistic": round(float(stat), 4),
                "p_value": round(float(p_val), 4),
                "reference_mean": round(ref_mean, 2),
                "production_mean": round(prod_mean, 2),
                "mean_shift": round(prod_mean - ref_mean, 2),
                "drifted": drifted,
            }
        else:
            ref_counts = ref_series.astype(str).value_counts(normalize=True)
            cur_counts = cur_series.astype(str).value_counts()
            categories = sorted(set(ref_counts.index).union(set(cur_counts.index)))
            obs = np.array([cur_counts.get(cat, 0) for cat in categories], dtype=float)
            exp_probs = np.array([ref_counts.get(cat, 1e-6) for cat in categories], dtype=float)
            exp_probs = exp_probs / exp_probs.sum()
            exp = exp_probs * obs.sum()
            stat, p_val = chisquare(f_obs=obs, f_exp=exp)
            drifted = bool(p_val < p_value_threshold)
            feature_results[col] = {
                "type": "categorical",
                "test": "chisquare",
                "status": "DRIFT" if drifted else "OK",
                "statistic": round(float(stat), 4),
                "p_value": round(float(p_val), 4),
                "reference_mean": None,
                "production_mean": None,
                "mean_shift": None,
                "drifted": drifted,
            }

        if drifted:
            drifted_features.append(col)

    total_checked = len(feature_results)
    drift_share = (len(drifted_features) / total_checked) if total_checked > 0 else 0.0
    dataset_drift = bool(drift_share >= drift_share_threshold)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "production_samples": int(len(current_df)),
        "dataset_drift": dataset_drift,
        "drift_share": round(float(drift_share), 4),
        "drift_share_threshold": drift_share_threshold,
        "p_value_threshold": p_value_threshold,
        "total_features_checked": total_checked,
        "drifted_features_count": len(drifted_features),
        "drifted_features": drifted_features,
        "features": feature_results,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Telecom Cell2Cell data drift check.")
    parser.add_argument("--current", type=str, default=None, help="Path to current/production CSV.")
    parser.add_argument("--output", type=str, default="reports/drift_report.json", help="Output JSON report path.")
    parser.add_argument("--p-value", type=float, default=0.05, help="Significance threshold.")
    parser.add_argument("--share-threshold", type=float, default=0.3, help="Fraction of drifted features to trigger dataset drift.")
    args = parser.parse_args()

    params = load_params()
    processed_dir = params["data"]["processed_dir"]

    ref_path = os.path.join(processed_dir, "X_train.csv")
    if args.current:
        cur_path = args.current
    elif os.path.exists(PROD_LOG_PATH):
        cur_path = PROD_LOG_PATH
    else:
        cur_path = os.path.join(processed_dir, "X_test.csv")

    ref_df = pd.read_csv(ref_path)
    cur_df = pd.read_csv(cur_path)

    report = detect_drift(
        reference_df=ref_df,
        current_df=cur_df,
        p_value_threshold=args.p_value,
        drift_share_threshold=args.share_threshold,
    )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)

    print(
        f"Drift check complete -> dataset_drift={report['dataset_drift']} "
        f"({report['drifted_features_count']}/{report['total_features_checked']} features drifted, "
        f"share={report['drift_share']:.2%})"
    )


if __name__ == "__main__":
    main()