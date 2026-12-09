"""Dataset acquisition helper for NetSentry.

Downloads UNSW-NB15 training and testing CSVs into ``data/`` from public
mirrors, falling back to ``sklearn.datasets.fetch_kddcup99`` formatted to a
compatible schema if mirrors are unreachable.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd
import requests
from sklearn.datasets import fetch_kddcup99
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

TRAIN_FILENAME = "UNSW_NB15_training-set.csv"
TEST_FILENAME = "UNSW_NB15_testing-set.csv"

MIRROR_BASES: Sequence[str] = (
    "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main",
    "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification",
)


def _download_file(url: str, dest: Path, timeout: int = 30) -> None:
    """Stream a remote CSV file to ``dest`` atomically via a temporary file."""
    tmp_path = dest.with_suffix(".csv.tmp")
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as handle:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        handle.write(chunk)
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _try_download_unsw(data_dir: Path, force: bool = False) -> bool:
    """Attempt to download UNSW-NB15 train/test CSVs from public mirrors."""
    train_path = data_dir / TRAIN_FILENAME
    test_path = data_dir / TEST_FILENAME

    if not force and train_path.exists() and test_path.exists():
        if train_path.stat().st_size > 0 and test_path.stat().st_size > 0:
            print(f"Found existing CSV files in {data_dir}; skipping download.")
            return True

    for base_url in MIRROR_BASES:
        print(f"Trying mirror: {base_url}")
        try:
            for filename in (TRAIN_FILENAME, TEST_FILENAME):
                dest = data_dir / filename
                url = f"{base_url}/{filename}"
                print(f"  Downloading {filename} ...")
                _download_file(url, dest)
                # Sanity check header to ensure we downloaded a valid CSV.
                sample = pd.read_csv(dest, nrows=5)
                if "label" not in sample.columns:
                    raise ValueError(
                        f"Downloaded {filename} from {url} is missing 'label' column."
                    )
            return True
        except Exception as exc:
            print(f"  Mirror failed ({exc}).")
            for filename in (TRAIN_FILENAME, TEST_FILENAME):
                partial = data_dir / filename
                if partial.exists():
                    partial.unlink()
    return False


def _decode_if_bytes(series: pd.Series) -> pd.Series:
    """Decode byte-string entries returned by sklearn datasets to UTF-8 str."""
    return series.map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else str(v))


def _generate_kddcup99_fallback(data_dir: Path) -> None:
    """Fallback: fetch KDD Cup 99 via scikit-learn and save UNSW-compatible CSVs."""
    print("All UNSW-NB15 mirrors unreachable; falling back to sklearn fetch_kddcup99...")
    bunch = fetch_kddcup99(
        percent10=True,
        as_frame=True,
        data_home=str(data_dir / ".sklearn_cache"),
    )
    df = bunch.frame.copy()

    # Decode byte strings in categorical/target columns.
    for col in ("protocol_type", "service", "flag", "labels"):
        if col in df.columns:
            df[col] = _decode_if_bytes(df[col])

    # Map KDD columns to UNSW-NB15 naming conventions so downstream preprocessing is uniform.
    df = df.rename(
        columns={
            "protocol_type": "proto",
            "flag": "state",
            "labels": "attack_cat",
        }
    )
    df["attack_cat"] = df["attack_cat"].str.rstrip(".")
    df["label"] = (df["attack_cat"] != "normal").astype(int)
    df.insert(0, "id", range(1, len(df) + 1))

    # Ensure numeric features have numeric dtypes.
    non_numeric = {"id", "proto", "service", "state", "attack_cat", "label"}
    for col in df.columns:
        if col not in non_numeric:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    train_df, test_df = train_test_split(
        df, test_size=0.3, random_state=42, stratify=df["label"]
    )
    train_df.to_csv(data_dir / TRAIN_FILENAME, index=False)
    test_df.to_csv(data_dir / TEST_FILENAME, index=False)
    print(f"Saved KDD Cup 99 fallback CSVs to {data_dir}.")


def verify_datasets(data_dir: Path) -> None:
    """Load the saved CSVs and print row counts, columns, and label breakdown."""
    for filename in (TRAIN_FILENAME, TEST_FILENAME):
        path = data_dir / filename
        df = pd.read_csv(path)
        label_counts = df["label"].value_counts().sort_index().to_dict()
        print(f"\n[{filename}]")
        print(f"  Path:    {path}")
        print(f"  Shape:   {df.shape[0]:,} rows x {df.shape[1]} columns")
        print(f"  Labels:  {label_counts} (0=normal, 1=attack)")
        print(f"  Columns: {list(df.columns)}")


def fetch_data(data_dir: Path = DATA_DIR, force: bool = False) -> None:
    """Ensure training and testing CSVs exist in ``data_dir`` and verify them."""
    data_dir.mkdir(parents=True, exist_ok=True)
    if not _try_download_unsw(data_dir, force=force):
        _generate_kddcup99_fallback(data_dir)
    verify_datasets(data_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch NetSentry dataset CSVs.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download CSVs even if they already exist in data/.",
    )
    args = parser.parse_args()
    fetch_data(force=args.force)
