"""Rating factors for the GLM and raw features for gradient boosting.

The GLM uses the same kind of banded rating factors an insurer would file in a
rate table, so every coefficient reads as a multiplier on the premium. The
gradient boosting model gets the raw values and finds its own splits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DRIVER_AGE_BANDS = ([17, 20, 25, 30, 40, 50, 60, 70, np.inf],
                    ["18-20", "21-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71+"])
VEHICLE_AGE_BANDS = ([-1, 0, 2, 5, 10, 15, np.inf],
                     ["0", "1-2", "3-5", "6-10", "11-15", "16+"])
BONUS_MALUS_BANDS = ([0, 50, 60, 75, 90, 100, 120, np.inf],
                     ["50", "51-60", "61-75", "76-90", "91-100", "101-120", "121+"])
VEHICLE_POWER_MIN, VEHICLE_POWER_MAX = 4, 12

GLM_FACTORS = ["DriverAge", "VehicleAge", "BonusMalus", "VehiclePower",
               "VehBrand", "VehGas", "Area", "Region"]
GLM_NUMERIC = ["LogDensity"]

GBM_NUMERIC = ["DrivAge", "VehAge", "BonusMalus", "VehPower", "LogDensity"]
GBM_CATEGORICAL = ["VehBrand", "VehGas", "Area", "Region"]
GBM_FEATURES = GBM_NUMERIC + GBM_CATEGORICAL


def band(values: pd.Series, bands: tuple[list[float], list[str]]) -> pd.Series:
    edges, labels = bands
    return pd.cut(values, bins=edges, labels=labels).astype(str)


def vehicle_power_band(values: pd.Series) -> pd.Series:
    clipped = values.clip(VEHICLE_POWER_MIN, VEHICLE_POWER_MAX).astype(int)
    return clipped.astype(str).where(clipped < VEHICLE_POWER_MAX, f"{VEHICLE_POWER_MAX}+")


def glm_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Banded rating factors plus log population density."""
    return pd.DataFrame({
        "DriverAge": band(df["DrivAge"], DRIVER_AGE_BANDS),
        "VehicleAge": band(df["VehAge"], VEHICLE_AGE_BANDS),
        "BonusMalus": band(df["BonusMalus"], BONUS_MALUS_BANDS),
        "VehiclePower": vehicle_power_band(df["VehPower"]),
        "VehBrand": df["VehBrand"].astype(str),
        "VehGas": df["VehGas"].astype(str),
        "Area": df["Area"].astype(str),
        "Region": df["Region"].astype(str),
        "LogDensity": np.log(df["Density"].clip(lower=1)),
    }, index=df.index)


def gbm_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["DrivAge", "VehAge", "BonusMalus", "VehPower"]].astype(float).copy()
    out["LogDensity"] = np.log(df["Density"].clip(lower=1))
    for col in GBM_CATEGORICAL:
        out[col] = df[col].astype("category")
    return out[GBM_FEATURES]
