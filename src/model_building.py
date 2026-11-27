import json
import os
import time
import warnings
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


def build_preprocessor(num_cols: list, cat_cols: list, scaler_name: str = "standard") -> ColumnTransformer:
    scaler = StandardScaler() if scaler_name == "standard" else MinMaxScaler()
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def create_classifier(model_name: str, trial: optuna.Trial, random_state: int):
    if model_name == "KNN":
        return KNeighborsClassifier(
            n_neighbors=trial.suggest_int("n_neighbors", 5, 25, step=2),
            weights=trial.suggest_categorical("weights", ["uniform", "distance"]),
            metric=trial.suggest_categorical("metric", ["euclidean", "manhattan"]),
            n_jobs=-1,
        )
    if model_name == "DecisionTree":
        return DecisionTreeClassifier(
            max_depth=trial.suggest_int("max_depth", 3, 12),
            min_samples_split=trial.suggest_int("min_samples_split", 5, 30),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 3, 20),
            criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
            class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
            random_state=random_state,
        )
    if model_name == "SVM":
        base_svc = LinearSVC(
            C=trial.suggest_float("C", 0.01, 10.0, log=True),
            class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
            max_iter=2000,
            random_state=random_state,
        )
        return CalibratedClassifierCV(base_svc, cv=3)
    if model_name == "GaussianNB":
        return GaussianNB(
            var_smoothing=trial.suggest_float("var_smoothing", 1e-11, 1e-6, log=True)
        )
    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 80, 200, step=30),
            max_depth=trial.suggest_int("max_depth", 5, 14),
            min_samples_split=trial.suggest_int("min_samples_split", 4, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 12),
            class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
            random_state=random_state,
            n_jobs=-1,
        )
    if model_name == "GradientBoosting":
        return HistGradientBoostingClassifier(
            max_iter=trial.suggest_int("max_iter", 60, 200, step=20),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 8),
            l2_regularization=trial.suggest_float("l2_regularization", 1e-4, 1.0, log=True),
            class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def evaluate_cv(pipeline_fn, X: pd.DataFrame, y: pd.Series, cv_folds: int, random_state: int):
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    train_scores, val_scores = [], []
    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]
        pipe = pipeline_fn()
        pipe.fit(X_tr, y_tr)
        train_scores.append(accuracy_score(y_tr, pipe.predict(X_tr)))
        val_scores.append(accuracy_score(y_va, pipe.predict(X_va)))
    return float(np.mean(train_scores)), float(np.mean(val_scores))


def main():
    params = load_params()
    processed_dir = params["data"]["processed_dir"]
    random_state = params["random_state"]
    cv_folds = params["cv_folds"]
    n_trials = params["n_trials"]
    n_trials_heavy = params["n_trials_heavy"]
    sel_cfg = params["selection"]
    meas_cfg = params["measurement"]

    X_train = pd.read_csv(os.path.join(processed_dir, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(processed_dir, "y_train.csv")).squeeze("columns")

    num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    feature_meta = {"numeric": {}, "categorical": {}}
    for col in num_cols:
        feature_meta["numeric"][col] = {
            "min": float(X_train[col].min()),
            "max": float(X_train[col].max()),
            "median": float(X_train[col].median()),
            "is_int": bool(pd.api.types.is_integer_dtype(X_train[col])),
        }
    for col in cat_cols:
        vals = sorted(X_train[col].dropna().astype(str).unique().tolist())
        mode_val = str(X_train[col].mode()[0]) if not X_train[col].mode().empty else vals[0]
        feature_meta["categorical"][col] = {
            "options": vals,
            "default": mode_val,
        }
    with open("models/feature_metadata.json", "w") as f:
        json.dump(feature_meta, f, indent=2)

    if len(X_train) > 15000:
        X_heavy, _, y_heavy, _ = train_test_split(
            X_train, y_train, train_size=15000, stratify=y_train, random_state=random_state
        )
    else:
        X_heavy, y_heavy = X_train, y_train

    mlflow.set_tracking_uri(params["tracking_uri"])
    mlflow.set_experiment(params["experiment_name"])

    models_list = ["KNN", "DecisionTree", "SVM", "GaussianNB", "RandomForest", "GradientBoosting"]
    heavy_models = {"KNN", "SVM"}
    records = []
    fitted_models = {}

    with mlflow.start_run(run_name="optuna_model_selection"):
        for model_name in models_list:
            print(f"Tuning {model_name}...")
            X_tune = X_heavy if model_name in heavy_models else X_train
            y_tune = y_heavy if model_name in heavy_models else y_train
            trials_count = n_trials_heavy if model_name in heavy_models else n_trials

            def objective(trial: optuna.Trial) -> float:
                scaler_name = trial.suggest_categorical("scaler", ["standard", "minmax"])

                def make_pipe():
                    return Pipeline([
                        ("preprocessor", build_preprocessor(num_cols, cat_cols, scaler_name)),
                        ("classifier", create_classifier(model_name, trial, random_state)),
                    ])

                tr_acc, va_acc = evaluate_cv(make_pipe, X_tune, y_tune, cv_folds, random_state)
                gap_pct = max(0.0, (tr_acc - va_acc) * 100.0)
                penalty = 0.0
                if sel_cfg.get("gap_penalty_in_search", True):
                    excess = max(0.0, gap_pct - sel_cfg["max_accuracy_gap_pct"])
                    penalty = (excess / 100.0) * sel_cfg.get("gap_penalty_weight", 1.0)
                return va_acc - penalty

            sampler = optuna.samplers.TPESampler(seed=random_state)
            study = optuna.create_study(direction="maximize", sampler=sampler)
            study.optimize(objective, n_trials=trials_count)

            best_params = study.best_params.copy()
            best_scaler = best_params.pop("scaler")

            def build_best_pipe():
                fixed_trial = optuna.trial.FixedTrial({"scaler": best_scaler, **best_params})
                return Pipeline([
                    ("preprocessor", build_preprocessor(num_cols, cat_cols, best_scaler)),
                    ("classifier", create_classifier(model_name, fixed_trial, random_state)),
                ])

            cv_tr_acc, cv_va_acc = evaluate_cv(build_best_pipe, X_tune, y_tune, cv_folds, random_state)
            gap_pct = (cv_tr_acc - cv_va_acc) * 100.0

            train_times = []
            best_pipe = None
            for _ in range(meas_cfg["training_time_repeats"]):
                t0 = time.perf_counter()
                best_pipe = build_best_pipe()
                best_pipe.fit(X_tune, y_tune)
                train_times.append(time.perf_counter() - t0)
            avg_train_sec = float(np.mean(train_times))

            tmp_path = f"models/_tmp_{model_name}.pkl"
            joblib.dump(best_pipe, tmp_path)
            size_mb = os.path.getsize(tmp_path) / (1024 * 1024)
            os.remove(tmp_path)

            sample_X = X_train.iloc[: meas_cfg["prediction_n_samples"]]
            pred_times = []
            for _ in range(meas_cfg["prediction_repeats"]):
                t0 = time.perf_counter()
                _ = best_pipe.predict(sample_X)
                pred_times.append((time.perf_counter() - t0) * 1000.0)
            avg_pred_ms = float(np.mean(pred_times))

            eligible = gap_pct < sel_cfg["max_accuracy_gap_pct"]
            fitted_models[model_name] = best_pipe

            with mlflow.start_run(run_name=model_name, nested=True):
                mlflow.log_params({"model": model_name, "scaler": best_scaler, **best_params})
                mlflow.log_metrics({
                    "cv_train_accuracy": cv_tr_acc,
                    "cv_val_accuracy": cv_va_acc,
                    "accuracy_gap_pct": gap_pct,
                    "model_size_mb": size_mb,
                    "training_time_seconds": avg_train_sec,
                    "prediction_time_ms": avg_pred_ms,
                })

            records.append({
                "model": model_name,
                "cv_train_accuracy": round(cv_tr_acc, 4),
                "cv_val_accuracy": round(cv_va_acc, 4),
                "accuracy_gap_pct": round(gap_pct, 2),
                "eligible": eligible,
                "model_size_mb": round(size_mb, 4),
                "training_time_seconds": round(avg_train_sec, 3),
                "prediction_time_ms": round(avg_pred_ms, 3),
                "best_params": {"scaler": best_scaler, **best_params},
            })

        df_comp = pd.DataFrame(records)
        eligible_df = df_comp[df_comp["eligible"]].copy()
        if eligible_df.empty:
            eligible_df = df_comp.sort_values("accuracy_gap_pct").head(1).copy()

        best_val = eligible_df["cv_val_accuracy"].max()
        tol = sel_cfg["accuracy_tolerance_pct"] / 100.0
        finalists = eligible_df[eligible_df["cv_val_accuracy"] >= (best_val - tol)].copy()

        weights = sel_cfg["weights"]
        score = np.zeros(len(finalists))
        for col, w in weights.items():
            col_min, col_max = finalists[col].min(), finalists[col].max()
            norm = (finalists[col] - col_min) / (col_max - col_min) if col_max > col_min else 0.0
            score += w * norm
        finalists["composite_cost"] = score
        champion_row = finalists.sort_values(["composite_cost", "cv_val_accuracy"], ascending=[True, False]).iloc[0]
        champion_name = champion_row["model"]

        joblib.dump(fitted_models[champion_name], "models/model.pkl")
        mlflow.log_param("champion_model", champion_name)
        mlflow.log_metric("champion_cv_val_accuracy", float(champion_row["cv_val_accuracy"]))

    df_comp.drop(columns=["best_params"]).to_csv("reports/model_comparison.csv", index=False)
    with open("reports/model_comparison.md", "w") as f:
        f.write(f"# Model Comparison (Champion: **{champion_name}**)\n\n")
        f.write(df_comp.drop(columns=["best_params"]).to_markdown(index=False))
        f.write("\n")

    selection_report = {
        "champion_model": champion_name,
        "selection_criteria": sel_cfg,
        "champion_details": champion_row.to_dict(),
        "all_models": records,
    }
    with open("reports/model_selection.json", "w") as f:
        json.dump(selection_report, f, indent=2)

    print(
        f"Champion selected: {champion_name} "
        f"(CV Val Acc={champion_row['cv_val_accuracy']:.4f}, Gap={champion_row['accuracy_gap_pct']:.2f}%)"
    )


if __name__ == "__main__":
    main()