import json
import os
import joblib
import numpy as np
import pandas as pd
import yaml


def test_model_and_reports_exist():
    required_paths = [
        "models/model.pkl",
        "models/feature_metadata.json",
        "reports/metrics.json",
        "reports/evaluation_details.json",
        "reports/model_selection.json",
        "reports/model_comparison.csv",
        "reports/model_comparison.md",
    ]
    for path in required_paths:
        assert os.path.exists(path), f"Missing required model/report artifact: {path}"


def test_model_inference_and_probabilities():
    model = joblib.load("models/model.pkl")
    with open("models/feature_metadata.json", "r") as f:
        meta = json.load(f)

    row = {}
    for col, info in meta["numeric"].items():
        row[col] = int(round(info["median"])) if info["is_int"] else float(info["median"])
    for col, info in meta["categorical"].items():
        row[col] = info["default"]

    ordered_cols = list(meta["numeric"].keys()) + list(meta["categorical"].keys())
    sample_df = pd.DataFrame([row, row])[ordered_cols]

    preds = model.predict(sample_df)
    probs = model.predict_proba(sample_df)

    assert len(preds) == 2
    assert set(preds).issubset({0, 1})
    assert probs.shape == (2, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert ((probs >= 0.0) & (probs <= 1.0)).all()


def test_champion_selection_and_metrics_quality():
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)
    with open("reports/metrics.json", "r") as f:
        metrics = json.load(f)
    with open("reports/model_selection.json", "r") as f:
        selection = json.load(f)

    for key in ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]:
        assert key in metrics, f"Metric '{key}' missing from reports/metrics.json"
        assert 0.0 <= metrics[key] <= 1.0

    assert metrics["test_accuracy"] >= 0.65, f"Unexpectedly low test accuracy: {metrics['test_accuracy']}"
    assert metrics["test_roc_auc"] >= 0.60, f"Unexpectedly low ROC-AUC: {metrics['test_roc_auc']}"

    assert "champion_model" in selection
    assert len(selection.get("all_models", [])) == 6
    max_gap = float(params["selection"]["max_accuracy_gap_pct"])
    champ_gap = float(selection["champion_details"]["accuracy_gap_pct"])
    assert champ_gap < max_gap, f"Champion overfitting gap {champ_gap}% exceeded {max_gap}%"