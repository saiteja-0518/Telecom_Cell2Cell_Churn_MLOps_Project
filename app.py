import json
import os
import joblib
import pandas as pd
import streamlit as st
from src.feature_engineering import add_telecom_features
from src.monitor_drift import PROD_LOG_PATH, detect_drift

st.set_page_config(
    page_title="Telecom Customer Churn Prediction",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def resolve_asset(asset_name: str, fallback_path: str) -> str:
    asset_path = os.path.join("streamlit_assets", asset_name)
    return asset_path if os.path.exists(asset_path) else fallback_path


MODEL_PATH = resolve_asset("model.pkl", "models/model.pkl")
META_PATH = resolve_asset("feature_metadata.json", "models/feature_metadata.json")
METRICS_PATH = resolve_asset("metrics.json", "reports/metrics.json")
SELECTION_PATH = resolve_asset("model_selection.json", "reports/model_selection.json")
COMP_CSV_PATH = resolve_asset("model_comparison.csv", "reports/model_comparison.csv")
REF_DATA_PATH = resolve_asset("X_train.csv", "data/processed/X_train.csv")
DRIFT_REPORT_PATH = resolve_asset("drift_report.json", "reports/drift_report.json")


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


@st.cache_data
def load_json(path: str):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None


@st.cache_data
def load_csv(path: str):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def log_production_inference(feat_df: pd.DataFrame):
    os.makedirs(os.path.dirname(PROD_LOG_PATH), exist_ok=True)
    write_header = not os.path.exists(PROD_LOG_PATH)
    feat_df.to_csv(PROD_LOG_PATH, mode="a", header=write_header, index=False)


def render_num_input(col: str, info: dict):
    if info["is_int"]:
        return st.number_input(
            col,
            min_value=int(info["min"]),
            max_value=int(info["max"]),
            value=int(round(info["median"])),
            step=1,
        )
    return st.number_input(
        col,
        min_value=float(info["min"]),
        max_value=float(info["max"]),
        value=float(round(info["median"], 2)),
        format="%.2f",
    )


def render_cat_input(col: str, info: dict):
    options = info["options"]
    default_idx = options.index(info["default"]) if info["default"] in options else 0
    return st.selectbox(col, options=options, index=default_idx)


def main():
    st.title("Telecom Customer Churn Prediction")

    if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
        st.error("Model artifacts not found. Run `dvc repro` first.")
        return

    model = load_model(MODEL_PATH)
    meta = load_json(META_PATH)
    metrics = load_json(METRICS_PATH)
    selection = load_json(SELECTION_PATH)
    comp_df = load_csv(COMP_CSV_PATH)

    engineered_cols = {"RevenuePerMinute", "DroppedBlockedRatio", "RecurringChargeShare"}
    raw_num_cols = [c for c in meta["numeric"].keys() if c not in engineered_cols]
    cat_cols = list(meta["categorical"].keys())

    tab1, tab2, tab3 = st.tabs([
        "Live Inference",
        "Model Lineage & Metrics",
        "Data Drift & Monitoring",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: LIVE INFERENCE
    # -------------------------------------------------------------------------
    with tab1:
        st.write("Enter subscriber profile, usage, and billing details below:")

        priority_cat = [
            "CreditRating", "PrizmCode", "Occupation", "MaritalStatus",
            "HandsetWebCapable", "ChildrenInHH", "Homeownership", "NewCellphoneUser",
        ]
        priority_cat = [c for c in priority_cat if c in cat_cols]
        other_cat = [c for c in cat_cols if c not in priority_cat]

        priority_num = [
            "MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge",
            "MonthsInService", "CurrentEquipmentDays", "DroppedCalls",
            "CustomerCareCalls", "OverageMinutes",
        ]
        priority_num = [c for c in priority_num if c in raw_num_cols]
        other_num = [c for c in raw_num_cols if c not in priority_num]

        with st.form("live_inference_form"):
            st.subheader("Subscriber & Plan Details")
            user_inputs = {}

            pair_count = max(len(priority_cat), len(priority_num))
            for i in range(pair_count):
                col_left, col_right = st.columns(2)
                with col_left:
                    if i < len(priority_cat):
                        c_name = priority_cat[i]
                        user_inputs[c_name] = render_cat_input(c_name, meta["categorical"][c_name])
                with col_right:
                    if i < len(priority_num):
                        n_name = priority_num[i]
                        user_inputs[n_name] = render_num_input(n_name, meta["numeric"][n_name])

            if other_cat or other_num:
                with st.expander("Additional Usage, Call & Account Features", expanded=False):
                    extra_pairs = max(len(other_cat), len(other_num))
                    for i in range(extra_pairs):
                        col_left, col_right = st.columns(2)
                        with col_left:
                            if i < len(other_cat):
                                c_name = other_cat[i]
                                user_inputs[c_name] = render_cat_input(c_name, meta["categorical"][c_name])
                        with col_right:
                            if i < len(other_num):
                                n_name = other_num[i]
                                user_inputs[n_name] = render_num_input(n_name, meta["numeric"][n_name])

            submitted = st.form_submit_button("Predict Churn", type="primary", use_container_width=True)

        if submitted:
            raw_df = pd.DataFrame([user_inputs])
            feat_df = add_telecom_features(raw_df)
            ordered_cols = list(meta["numeric"].keys()) + cat_cols
            feat_df = feat_df[ordered_cols]

            pred = int(model.predict(feat_df)[0])
            prob = float(model.predict_proba(feat_df)[0][1])
            log_production_inference(feat_df)

            st.divider()
            r1, r2 = st.columns(2)
            r1.metric("Prediction", "Churn (Yes)" if pred == 1 else "Not Churn (No)")
            r2.metric("Churn Probability", f"{prob:.2%}")

            if pred == 1:
                st.error("High risk of subscriber churn detected.")
            else:
                st.success("Subscriber is predicted to remain retained.")

    # -------------------------------------------------------------------------
    # TAB 2: MODEL LINEAGE & METRICS
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader("Champion Model & Holdout Evaluation")
        if selection and metrics:
            c1, c2, c3 = st.columns(3)
            c1.metric("Champion Model", selection.get("champion_model", "N/A"))
            c2.metric("Test Accuracy", f"{metrics['test_accuracy']:.2%}")
            c3.metric("Test ROC-AUC", f"{metrics['test_roc_auc']:.4f}")

            m1, m2, m3 = st.columns(3)
            m1.metric("Precision", f"{metrics['test_precision']:.4f}")
            m2.metric("Recall", f"{metrics['test_recall']:.4f}")
            m3.metric("F1 Score", f"{metrics['test_f1']:.4f}")

        if comp_df is not None:
            st.subheader("Optuna Multi-Model Comparison")
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 3: PRODUCTION DATA DRIFT & QUALITY MONITORING
    # -------------------------------------------------------------------------
    with tab3:
        st.header("Production Data Drift & Quality Monitoring")
        st.markdown(
            "Compares live production inference logs against the training reference distribution "
            "using the **Kolmogorov-Smirnov (KS) two-sample test**."
        )

        logged_count = 0
        if os.path.exists(PROD_LOG_PATH):
            logged_count = len(pd.read_csv(PROD_LOG_PATH))

        top_left, top_right = st.columns([2, 1])
        with top_left:
            st.metric("Logged Production Inferences", logged_count)
        with top_right:
            st.write("")
            run_clicked = st.button("Run Drift Check", type="primary", use_container_width=True)

        active_drift_path = "reports/drift_report.json" if os.path.exists("reports/drift_report.json") else DRIFT_REPORT_PATH

        if run_clicked:
            cur_path = PROD_LOG_PATH if os.path.exists(PROD_LOG_PATH) else "data/processed/X_test.csv"
            if os.path.exists(REF_DATA_PATH) and os.path.exists(cur_path):
                report = detect_drift(pd.read_csv(REF_DATA_PATH), pd.read_csv(cur_path))
                os.makedirs("reports", exist_ok=True)
                with open("reports/drift_report.json", "w") as f:
                    json.dump(report, f, indent=2)
                active_drift_path = "reports/drift_report.json"
                st.cache_data.clear()

        drift_report = load_json(active_drift_path)
        if drift_report:
            drifted_cnt = drift_report["drifted_features_count"]
            total_cnt = drift_report["total_features_checked"]
            share_pct = drift_report["drift_share"] * 100.0

            if drift_report["dataset_drift"]:
                st.error(f"DRIFT ALERT — {drifted_cnt} / {total_cnt} features drifted ({share_pct:.1f}%)")
            else:
                st.success(f"HEALTHY DISTRIBUTION — {drifted_cnt} / {total_cnt} features drifted ({share_pct:.1f}%)")

            rows = []
            for fname, fstats in drift_report.get("features", {}).items():
                if fstats.get("type") == "numeric":
                    rows.append({
                        "Feature": fname,
                        "Status": fstats.get("status", "DRIFT" if fstats["drifted"] else "OK"),
                        "p-value": fstats["p_value"],
                        "KS Statistic": fstats["statistic"],
                        "Reference Mean": fstats.get("reference_mean"),
                        "Production Mean": fstats.get("production_mean"),
                        "Mean Shift": fstats.get("mean_shift"),
                    })
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info("Submit predictions in Live Inference and click **Run Drift Check** to inspect feature drift.")


if __name__ == "__main__":
    main()