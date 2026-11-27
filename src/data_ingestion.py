import os
import pandas as pd
import yaml


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


def main():
    params = load_params()
    raw_path = params["data"]["raw_path"]
    ingested_path = params["data"]["ingested_path"]
    target_col = params["data"]["target_col"]

    df = pd.read_csv(raw_path)
    df = df.dropna(subset=[target_col]).drop_duplicates().reset_index(drop=True)

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip().replace({"nan": pd.NA, "None": pd.NA})

    os.makedirs(os.path.dirname(ingested_path), exist_ok=True)
    df.to_csv(ingested_path, index=False)
    print(f"Ingestion complete: {df.shape[0]} rows, {df.shape[1]} cols -> {ingested_path}")


if __name__ == "__main__":
    main()