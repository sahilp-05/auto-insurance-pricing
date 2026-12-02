"""The exported rating table must reproduce the fitted GLM exactly."""

import numpy as np
import pandas as pd

from claims_pricing import models, rating_table


def _synthetic_book(n=4000, seed=7):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "DrivAge": rng.integers(18, 90, n), "VehAge": rng.integers(0, 25, n),
        "BonusMalus": rng.integers(50, 150, n), "VehPower": rng.integers(4, 15, n),
        "VehBrand": rng.choice(["B1", "B2", "B12"], n), "VehGas": rng.choice(["Diesel", "Regular"], n),
        "Area": rng.choice(list("ABCDEF"), n), "Region": rng.choice(["R11", "R24", "R82"], n),
        "Density": rng.integers(1, 20000, n), "Exposure": rng.uniform(0.1, 1.0, n),
    })
    rate = 0.05 * np.exp(0.01 * (df["BonusMalus"] - 50))
    df["ClaimNb"] = rng.poisson(rate * df["Exposure"])
    df["Frequency"] = df["ClaimNb"] / df["Exposure"]
    df["ClaimAmount"] = np.where(df["ClaimNb"] > 0, rng.gamma(2.0, 1000.0, n) * df["ClaimNb"], 0.0)
    df["AvgClaimAmount"] = df["ClaimAmount"] / df["ClaimNb"].where(df["ClaimNb"] > 0)
    return df


def test_exported_table_matches_glm(tmp_path):
    df = _synthetic_book()
    freq, sev = models.fit_frequency_glm(df), models.fit_severity_glm(df)
    table = rating_table.export(freq, sev, df, tmp_path / "model.json")
    np.testing.assert_allclose(rating_table.score(table["frequency"], df), freq.predict(df), rtol=1e-10)
    np.testing.assert_allclose(rating_table.score(table["severity"], df), sev.predict(df), rtol=1e-10)


def test_relativity_of_reference_level_is_one(tmp_path):
    df = _synthetic_book()
    table = rating_table.export(models.fit_frequency_glm(df), models.fit_severity_glm(df), df,
                                tmp_path / "model.json")
    ref = table["reference_levels"]
    rels = rating_table.relativities(table["frequency"], ref, "BonusMalus")
    assert rels[ref["BonusMalus"]] == 1.0
