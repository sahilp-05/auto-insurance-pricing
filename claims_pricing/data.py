"""Download, load and clean the French motor insurance data (freMTPL2).

The data ships with the CASdatasets R package as two tables:

* freMTPL2freq: one row per policy (677,991 policies) with the exposure in years,
  the number of claims and the rating variables.
* freMTPL2sev: one row per claim with the claim amount in euros.

Cleaning follows the conventions used in the actuarial literature for this data
(Noll, Salzmann and Wuthrich, 2018):

* claim counts above 4 are capped, since the few policies with 5 to 16 claims
  are believed to be data errors;
* exposure is capped at one policy year;
* a policy's total claim cost is capped at 200,000 euros so a handful of extreme
  losses do not dominate the severity fit;
* claims with no matching amount in the severity table are dropped from the
  claim count so the two tables agree.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/dutangc/CASdatasets/master/data/"
FILES = {"freq": "freMTPL2freq.rda", "sev": "freMTPL2sev.rda"}
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

MAX_CLAIMS = 4
MAX_EXPOSURE = 1.0
MAX_POLICY_LOSS = 200_000.0

CATEGORICAL = ["VehBrand", "VehGas", "Area", "Region"]


def download(data_dir: Path = DATA_DIR, force: bool = False) -> dict[str, Path]:
    """Fetch the two .rda files from the CASdatasets repository if missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, name in FILES.items():
        path = data_dir / name
        if force or not path.exists():
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(BASE_URL + name, path)
        paths[key] = path
    return paths


def load_raw(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the raw policy table and claim table into pandas."""
    import pyreadr  # imported lazily so the tests do not need it

    paths = download(data_dir)
    freq = pyreadr.read_r(paths["freq"])["freMTPL2freq"]
    sev = pyreadr.read_r(paths["sev"])["freMTPL2sev"]
    return freq, sev


def clean(freq: pd.DataFrame, sev: pd.DataFrame) -> pd.DataFrame:
    """Join claim amounts onto policies and apply the caps described above."""
    policies = freq.copy()
    policies["IDpol"] = policies["IDpol"].astype(str).astype(float).astype(int)
    for col in CATEGORICAL:
        policies[col] = policies[col].astype(str).str.strip("'")

    claims = sev.copy()
    claims["IDpol"] = claims["IDpol"].astype(str).astype(float).astype(int)
    loss_by_policy = claims.groupby("IDpol")["ClaimAmount"].sum()

    df = policies.merge(
        loss_by_policy.rename("ClaimAmount"), left_on="IDpol", right_index=True, how="left"
    )
    df["ClaimAmount"] = df["ClaimAmount"].fillna(0.0).clip(upper=MAX_POLICY_LOSS)
    df["ClaimNb"] = df["ClaimNb"].clip(upper=MAX_CLAIMS).astype(int)
    df["Exposure"] = df["Exposure"].clip(upper=MAX_EXPOSURE)

    # A claim count with no recorded cost cannot be used for pricing.
    df.loc[(df["ClaimAmount"] == 0) & (df["ClaimNb"] > 0), "ClaimNb"] = 0

    df["Frequency"] = df["ClaimNb"] / df["Exposure"]
    df["AvgClaimAmount"] = df["ClaimAmount"] / df["ClaimNb"].where(df["ClaimNb"] > 0)
    df["LossCost"] = df["ClaimAmount"] / df["Exposure"]
    return df.reset_index(drop=True)


def load_clean(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    freq, sev = load_raw(data_dir)
    return clean(freq, sev)
