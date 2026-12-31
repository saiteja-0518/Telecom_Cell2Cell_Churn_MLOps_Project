# 📡 Telecom Customer Churn Prediction — End-to-End MLOps Pipeline

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.14-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![Optuna](https://img.shields.io/badge/Optuna-HPT-purple)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2)
![DVC](https://img.shields.io/badge/DVC-Versioning-945DD6)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)
![AWS](https://img.shields.io/badge/AWS-S3%20%7C%20EC2-FF9900)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)

An end-to-end, reproducible **Machine Learning Operations (MLOps)** system for **Telecom Customer Churn Prediction** built on the **Cell2Cell dataset** (`51,047` records, `58` cleaned features). This project covers the full production ML lifecycle: data & artifact versioning with DVC + AWS S3, automated multi-model Bayesian hyperparameter tuning with Optuna, MLflow experiment tracking, automated testing with Pytest, CI/CD quality gates and scheduled continuous retraining via GitHub Actions, Docker containerization, live data drift monitoring via the Kolmogorov-Smirnov (KS) two-sample test, and cloud deployment on AWS EC2.

---

## 📁 Repository Directory Structure

```text
Telecom_Cell2Cell_Churn_MLOps_Project/
├── .dvc/                                   # DVC internal configuration and cache tracking
├── .github/workflows/
│   ├── main.yaml                           # CI/CD: Test, DVC Repro, Quality Gate, Docker Smoke
│   └── scheduled_drift_retrain.yaml        # CT: Scheduled Drift Monitor, Alerts & Auto-Retrain
├── data/
│   ├── raw/                                # Source raw dataset (cell2celltrain_cleaned.csv)
│   ├── ingested/                           # Ingested and validated raw data
│   ├── processed/                          # Train/Test splits (X_train.csv, etc.)
│   └── monitoring/                         # Append-only production inference logs
├── models/                                 # Trained candidate models & active champion model
│   └── model.pkl                           # Active champion model used in production
├── reports/                                # Generated audit, metrics, and monitoring reports
│   ├── drift_report.json                   # Structured Kolmogorov-Smirnov drift statistics
│   ├── evaluation_details.json             # Detailed classification report & benchmarks
│   ├── metrics.json                        # Flat metrics tracked by DVC
│   ├── model_comparison.csv                # Benchmark metrics across all 6 models
│   ├── model_comparison.md                 # Markdown benchmark table (CI summary)
│   └── model_selection.json                # Champion selection rationale & scoring weights
├── src/                                    # Modular pipeline source code
│   ├── __init__.py
│   ├── data_ingestion.py                   # Ingests and validates raw telecom data
│   ├── data_preprocessing.py               # Cleaning, deduplication & stratified train/test split
│   ├── feature_engineering.py              # Feature creation & transformation utilities
│   ├── model_building.py                   # Optuna HPT, CV, multi-criteria champion selection
│   ├── model_evaluation.py                 # Independent evaluation on holdout test set
│   └── monitor_drift.py                    # Inference logging & KS two-sample drift detector
├── streamlit_assets/                       # Bundled artifacts for lightweight serving
├── tests/                                  # Automated test suite (pytest)
├── .dockerignore                           # Docker build context exclusions
├── .dvcignore                              # DVC tracking exclusions
├── .gitignore                              # Git exclusions
├── app.py                                  # 3-tab Streamlit production web application
├── Dockerfile                              # Production container definition
├── dvc.lock                                # Cryptographic manifest of DVC stage executions
├── dvc.yaml                                # Declarative 5-stage DVC pipeline definition
├── params.yaml                             # Centralized configuration parameters
└── requirements.txt                        # Project & serving dependencies
```

---

## ⚡ Core MLOps Pillars in this Project

### 1. Data & Pipeline Versioning (DVC + AWS S3)
The 5-stage ML pipeline is declared in `dvc.yaml` and backed by **AWS S3** remote storage for versioning datasets and model artifacts. DVC caches intermediate stages and skips unchanged steps via hash matching:
```bash
dvc repro
```

### 2. Multi-Model Competition & Champion Selection
`src/model_building.py` runs Bayesian hyperparameter optimization (**Optuna**) with cross-validation across **6 classification algorithms** and logs runs to **MLflow**:
* K-Nearest Neighbors (`KNN`)
* Decision Tree (`DecisionTree`)
* Support Vector Machine (`SVM`)
* Gaussian Naive Bayes (`GaussianNB`)
* Random Forest (`RandomForest`)
* Gradient Boosting (`GradientBoosting`)

**Current Champion Model (`DecisionTree`) — Holdout Evaluation:**
* **Test Accuracy:** `71.48%`
* **Test ROC-AUC:** `0.6149`
* **Precision:** `0.6389`
* **Recall:** `0.0235`
* **F1 Score:** `0.0452`

*(See `reports/model_comparison.csv` for full cross-validation metrics and model sizes across all 6 candidates.)*

### 3. Continuous Integration & Continuous Training (GitHub Actions)
* **CI/CD (`.github/workflows/main.yaml`):** Runs automated `pytest` tests, reproduces the DVC pipeline, checks quality gates, and validates the Docker build.
* **CT (`.github/workflows/scheduled_drift_retrain.yaml`):** Scheduled drift monitoring and automated retraining workflow when production data distributions shift.

### 4. Production Data Drift Monitoring
`src/monitor_drift.py` compares live production inference logs against the training reference distribution using the **Kolmogorov-Smirnov (KS) two-sample statistical test**, writing structured outputs to `reports/drift_report.json` and surfacing drift status (`OK` vs. drifted features) directly inside the Streamlit app.

---

## 🚀 Quickstart Guide

### 1. Clone & Set Up Environment
```bash
git clone [https://github.com/saiteja-0518/Telecom_Cell2Cell_Churn_MLOps_Project.git](https://github.com/saiteja-0518/Telecom_Cell2Cell_Churn_MLOps_Project.git)
cd Telecom_Cell2Cell_Churn_MLOps_Project

python -m venv myenv
# Windows:
myenv\Scripts\activate
# Linux/macOS:
source myenv/bin/activate

pip install -r requirements.txt
```

### 2. Run the DVC Pipeline
```bash
dvc repro
dvc metrics show
```

### 3. Run the Test Suite
```bash
pytest tests/ -v
```

### 4. Launch the Streamlit Application
```bash
streamlit run app.py
```
The app includes three tabs:
* **Live Inference:** Enter subscriber profile, usage, and billing details for real-time churn prediction.
* **Model Lineage & Metrics:** Inspect the active champion model metrics and the Optuna multi-model comparison table.
* **Data Drift & Monitoring:** Run on-demand KS-test drift checks comparing logged production inferences against the training reference distribution.

---

## 🐳 Docker Deployment

```bash
# Build the Docker image
docker build -t telecom-churn-mlops:latest .

# Run the container
docker run -d -p 8502:8501 --name telecom-churn-app telecom-churn-mlops:latest

# Verify running container
docker ps
```

---

## ☁️ Cloud Deployment (AWS)
* **AWS S3:** Used as DVC remote storage for datasets and model artifacts (`dvc push` / `dvc pull`).
* **AWS EC2 (`t3.micro`):** Runs the containerized Streamlit application exposed on port `8502`.

---
