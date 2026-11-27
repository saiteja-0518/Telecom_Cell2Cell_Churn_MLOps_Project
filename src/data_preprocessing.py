import os
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


def main():
    params = load_params()
    ingested_path = params["data"]["ingested_path"]
    processed_dir = params["data"]["processed_dir"]
    target_col = params["data"]["target_col"]
    drop_cols = params["data"].get("drop_cols", [])
    test_size = params["test_size"]
    random_state = params["random_state"]

    df = pd.read_csv(ingested_path)
    cols_to_drop = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    df[target_col] = df[target_col].map({"Yes": 1, "No": 0}).astype(int)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_state,
    )

    os.makedirs(processed_dir, exist_ok=True)
    train_df.to_csv(os.path.join(processed_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(processed_dir, "test.csv"), index=False)
    print(
        f"Preprocessing complete: train={train_df.shape}, test={test_df.shape} "
        f"(churn rate={train_df[target_col].mean():.2%})"
    )


if __name__ == "__main__":
    main()