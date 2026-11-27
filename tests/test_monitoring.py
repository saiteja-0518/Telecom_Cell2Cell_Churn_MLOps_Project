import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from src.monitor_drift import detect_drift


def test_detect_drift_no_shift():
    rng = np.random.default_rng(42)
    ref = pd.DataFrame({
        "MonthlyRevenue": rng.normal(60.0, 15.0, 500),
        "MonthlyMinutes": rng.normal(500.0, 120.0, 500),
        "CreditRating": rng.choice(["1-Highest", "2-High", "3-Good"], size=500),
    })

    report = detect_drift(ref, ref.copy(), p_value_threshold=0.05, drift_share_threshold=0.3)
    assert report["dataset_drift"] is False
    assert report["drifted_features_count"] == 0
    assert report["drift_share"] == 0.0
    assert report["total_features_checked"] == 3


def test_detect_drift_with_severe_shift():
    rng = np.random.default_rng(42)
    ref = pd.DataFrame({
        "MonthlyRevenue": rng.normal(60.0, 10.0, 500),
        "MonthlyMinutes": rng.normal(500.0, 100.0, 500),
        "CreditRating": rng.choice(["1-Highest", "2-High"], size=500),
    })
    shifted = pd.DataFrame({
        "MonthlyRevenue": rng.normal(240.0, 10.0, 500),
        "MonthlyMinutes": rng.normal(1900.0, 100.0, 500),
        "CreditRating": rng.choice(["7-Lowest"], size=500),
    })

    report = detect_drift(ref, shifted, p_value_threshold=0.05, drift_share_threshold=0.3)
    assert report["dataset_drift"] is True
    assert report["drifted_features_count"] == 3
    assert set(report["drifted_features"]) == {"MonthlyRevenue", "MonthlyMinutes", "CreditRating"}


def test_monitor_drift_cli_generates_valid_report(tmp_path):
    out_file = tmp_path / "drift_report.json"
    result = subprocess.run(
        [sys.executable, "src/monitor_drift.py", "--output", str(out_file)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"monitor_drift.py failed: {result.stderr}"
    assert os.path.exists(out_file)

    with open(out_file, "r") as f:
        data = json.load(f)

    for key in ["timestamp_utc", "dataset_drift", "drift_share", "total_features_checked", "features"]:
        assert key in data
    assert isinstance(data["dataset_drift"], bool)
    assert data["total_features_checked"] > 0