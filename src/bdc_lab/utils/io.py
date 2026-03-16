"""
src/bdc_lab/utils/io.py
Lightweight I/O helpers used throughout the pipeline.
"""

from pathlib import Path

import pandas as pd


def save_csv(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    """Write a DataFrame to CSV, creating parent directories if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)


def load_csv(path: Path, **kwargs) -> pd.DataFrame:
    """Read a CSV file into a DataFrame. Raises FileNotFoundError if missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    return pd.read_csv(path, **kwargs)


def save_parquet(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    """Write a DataFrame to Parquet (faster for large feature tables)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=index)


def load_parquet(path: Path, **kwargs) -> pd.DataFrame:
    """Read a Parquet file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet not found: {path}")
    return pd.read_parquet(path, **kwargs)