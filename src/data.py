"""Data loading, caching, and preprocessing module for uplift modeling datasets.

Supports:
- Hillstrom MineThatData E-Mail Analytics Challenge (64,000 customers, 3 arms)
- Criteo AI Lab Uplift Benchmark v2.1 (~13.9M rows, imbalanced arms)
"""

import os
import gzip
import shutil
import urllib.request
import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Dict, Any

HILLSTROM_URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)

CRITEO_URL = "http://go.criteo.net/criteo-research-uplift-v2.1.csv.gz"


def download_file(
    url: str,
    target_path: str,
    timeout: int = 60,
    force: bool = False,
) -> str:
    """Download a remote file if it does not already exist locally.

    Args:
        url: Remote URL of dataset.
        target_path: Local filesystem destination path.
        timeout: Socket timeout in seconds.
        force: If True, re-download even if file exists.

    Returns:
        Target file path.
    """
    if os.path.exists(target_path) and not force and os.path.getsize(target_path) > 0:
        return target_path

    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
    temp_path = f"{target_path}.tmp"

    print(f"Downloading from {url} to {target_path}...")
    headers = {"User-Agent": "UpliftIncrementality/1.0 (Research/Academic Tool)"}
    req = urllib.request.Request(url, headers=headers)

    with urllib.request.urlopen(req, timeout=timeout) as response, open(temp_path, "wb") as out_file:
        shutil.copyfileobj(response, out_file)

    os.replace(temp_path, target_path)
    print(f"Downloaded successfully: {target_path} ({os.path.getsize(target_path)} bytes)")
    return target_path


def load_hillstrom(
    data_dir: str = "data",
    subset_arms: Optional[List[str]] = ("Womens E-Mail", "No E-Mail"),
    encode_categoricals: bool = True,
    drop_first: bool = False,
    return_X_y_w: bool = False,
    outcome_col: str = "visit",
    force_download: bool = False,
) -> Any:
    """Load and preprocess the Hillstrom MineThatData Email Challenge dataset.

    Args:
        data_dir: Directory where raw CSV is stored.
        subset_arms: List of arms to retain, e.g. ['Womens E-Mail', 'No E-Mail'].
                     If None, retains all three arms.
        encode_categoricals: If True, one-hot encodes zip_code, channel, and history_segment.
        drop_first: Whether to drop first dummy level in one-hot encoding.
        return_X_y_w: If True, returns (X, y, treatment, df). Otherwise returns preprocessed df.
        outcome_col: Target outcome column ('visit', 'conversion', or 'spend').
        force_download: Re-download raw CSV even if cached.

    Returns:
        DataFrame or tuple (X, y, treatment, df).
    """
    target_csv = os.path.join(data_dir, "hillstrom.csv")
    download_file(HILLSTROM_URL, target_csv, force=force_download)

    df = pd.read_csv(target_csv)

    # Standardize column names (lowercase, stripped)
    df.columns = [c.strip().lower() for c in df.columns]

    # Filter arms if subset requested
    if subset_arms is not None:
        subset_arms = list(subset_arms)
        df = df[df["segment"].isin(subset_arms)].copy().reset_index(drop=True)

    # Binary treatment assignment
    # By default, 'No E-Mail' is control (0); treated arms are 1
    df["treatment"] = (df["segment"] != "No E-Mail").astype(int)

    # Categorical encoding
    raw_feature_cols = [
        "recency",
        "history",
        "mens",
        "womens",
        "zip_code",
        "newbie",
        "channel",
        "history_segment",
    ]

    processed_df = df.copy()

    if encode_categoricals:
        cat_cols = ["zip_code", "channel", "history_segment"]
        encoded_dummies = pd.get_dummies(
            processed_df[cat_cols],
            prefix=cat_cols,
            drop_first=drop_first,
            dtype=int,
        )
        non_cat_cols = [c for c in raw_feature_cols if c not in cat_cols]
        feature_df = pd.concat([processed_df[non_cat_cols], encoded_dummies], axis=1)
    else:
        feature_df = processed_df[raw_feature_cols].copy()

    if return_X_y_w:
        X = feature_df
        y = processed_df[outcome_col].values
        w = processed_df["treatment"].values
        return X, y, w, processed_df

    return processed_df


def load_criteo(
    data_dir: str = "data",
    sample_size: Optional[int] = None,
    random_state: int = 42,
    return_X_y_w: bool = False,
    outcome_col: str = "visit",
    force_download: bool = False,
) -> Any:
    """Load and preprocess the Criteo Uplift v2.1 benchmark dataset.

    Args:
        data_dir: Directory where raw compressed CSV is stored.
        sample_size: Number of rows to sample for fast iteration (None for full dataset).
        random_state: Random seed for sampling.
        return_X_y_w: If True, returns (X, y, treatment, df). Otherwise returns df.
        outcome_col: Target outcome column ('visit' or 'conversion').
        force_download: Re-download raw data even if cached.

    Returns:
        DataFrame or tuple (X, y, treatment, df).
    """
    target_gz = os.path.join(data_dir, "criteo-uplift-v2.1.csv.gz")
    download_file(CRITEO_URL, target_gz, force=force_download)

    if sample_size is not None:
        # Load with nrows or reservoir sample
        # Reading compressed CSV chunked or with nrows
        df = pd.read_csv(target_gz, compression="gzip", nrows=sample_size * 2)
        if len(df) > sample_size:
            df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
    else:
        df = pd.read_csv(target_gz, compression="gzip")

    feature_cols = [f"f{i}" for i in range(12)]

    if return_X_y_w:
        X = df[feature_cols].copy()
        y = df[outcome_col].values
        w = df["treatment"].values
        return X, y, w, df

    return df
