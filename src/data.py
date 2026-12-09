"""Step 2 - Data: verify FinAccess 2024, build the adult x product matrix, split by cluster."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src import config

ITEMS = list(config.PRODUCTS.values())

# Long survey answer labels -> short readable ones.
SHORT_LABELS = {
    "phone_ownership": {
        "I own a mobile that only I use/Nina simu ambayo ni mimi tu ninaitumia": "Own phone",
        "I own a mobile phone that both me and others use/Nina simu ya mkononi ambayo mim": "Own, shared",
        "I don’t own a mobile phone but am able to use someone else’s phone regularly": "Borrow phone",
        "I don’t own or use a mobile phone/Sina wala situmii simu ya mkononi": "No phone",
    },
    "internet_frequency": {
        'Daily/"Kila siku"': "Daily", 'Weekly/Kila wiki"': "Weekly", 'Monthly/Mara moja kwa mwezi"': "Monthly",
        'Less ofteN/Mara kwa mara"': "Less often", 'Never/Situmii"': "Never",
    },
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load() -> pd.DataFrame:
    """One row per adult: user columns plus one 0/1 column per product. Cached as parquet."""
    if config.PROCESSED_FILE.exists():
        return pd.read_parquet(config.PROCESSED_FILE)
    import pyreadstat

    if not config.RAW_FILE.exists():
        raise FileNotFoundError(f"Put 2024_Finaccess_Publicdata.dta in {config.RAW_DIR} (see README).")
    if sha256(config.RAW_FILE) != config.RAW_SHA256:
        raise ValueError("The file does not match the official FinAccess 2024 public file.")
    cols = list(config.USER_COLUMNS) + list(config.PRODUCTS)
    labelled, _ = pyreadstat.read_dta(config.RAW_FILE, usecols=list(config.USER_COLUMNS), apply_value_formats=True)
    raw, _ = pyreadstat.read_dta(config.RAW_FILE, usecols=cols)
    df = labelled.rename(columns=config.USER_COLUMNS)
    for code, name in config.PRODUCTS.items():
        df[name] = raw[code].fillna(0).astype(int).to_numpy()
    df = df[raw["filt"].to_numpy() == 1].drop(columns="adult").reset_index(drop=True)
    df["has_smartphone"] = (raw.loc[raw["filt"] == 1, "S2__2"].to_numpy() == 1).astype(int)
    df["has_id"] = df["has_id"].astype(str).str.startswith("Has ID").astype(int)
    for c in config.USER_CATEGORICAL:
        s = df[c].astype(str).replace(SHORT_LABELS.get(c, {}))
        refused = s.str.contains("Refused|Don't Know|DO NOT READ", case=False) | s.isin(["nan", ""])
        df[c] = s.where(~refused, "Unknown")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    config.PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.PROCESSED_FILE, index=False)
    return df


def matrix(df: pd.DataFrame) -> np.ndarray:
    return df[ITEMS].to_numpy(dtype=np.int8)


def cluster_split(df: pd.DataFrame) -> pd.Series:
    """Whole survey clusters go to train/valid/test (70/15/15) within each county."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    part = {}
    for _, g in df.groupby("county", observed=True):
        clusters = g[config.CLUSTER].unique()
        rng.shuffle(clusters)
        a = int(round(len(clusters) * config.TRAIN_FRACTION))
        b = int(round(len(clusters) * (config.TRAIN_FRACTION + config.VALID_FRACTION)))
        for i, c in enumerate(clusters):
            part[c] = "train" if i < a else "valid" if i < b else "test"
    return df[config.CLUSTER].map(part)
