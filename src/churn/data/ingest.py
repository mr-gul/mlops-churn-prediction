"""Stage 1 - pull the dataset from the Hugging Face Hub and write train/validation/test parquet."""

from __future__ import annotations

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from churn.config import ROOT, load_params, to_snake


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={c: to_snake(c) for c in df.columns})


def main() -> None:
    p = load_params()["data"]
    out_dir = ROOT / p["raw_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(p["hf_dataset"])
    frames = {name: normalize_columns(split.to_pandas()) for name, split in ds.items()}
    target = p["target"]

    if {"train", "validation", "test"} <= frames.keys():
        splits = {k: frames[k] for k in ("train", "validation", "test")}
    else:
        df = pd.concat(frames.values(), ignore_index=True).drop_duplicates()
        train_val, test = train_test_split(
            df, test_size=p["test_size"], stratify=df[target], random_state=p["seed"]
        )
        train, val = train_test_split(
            train_val,
            test_size=p["val_size"],
            stratify=train_val[target],
            random_state=p["seed"],
        )
        splits = {"train": train, "validation": val, "test": test}

    for name, df in splits.items():
        path = out_dir / f"{name}.parquet"
        df.reset_index(drop=True).to_parquet(path, index=False)
        print(f"[ingest] {name}: {len(df)} rows, churn rate={df[target].mean():.3f} -> {path}")


if __name__ == "__main__":
    main()
