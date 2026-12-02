"""Turn the fitted GLMs into a plain rating table.

Each rating factor level gets a coefficient, so a premium is just the base rate
times one multiplier per factor. The same JSON file powers the browser based
premium calculator in ``docs/``, and ``score`` reproduces the GLM predictions
from that file so the two can never drift apart.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from .features import GLM_FACTORS, glm_frame
from .models import RatingGLM


def _glm_terms(model: RatingGLM) -> dict:
    prep = model.pipeline.named_steps["prep"]
    glm = model.pipeline.named_steps["glm"]
    encoder = prep.named_transformers_["factors"]
    scaler = prep.named_transformers_["numeric"]
    coefs = glm.coef_
    n_onehot = sum(len(c) for c in encoder.categories_)

    factors, i = {}, 0
    for name, levels in zip(GLM_FACTORS, encoder.categories_):
        factors[name] = {str(level): float(coefs[i + j]) for j, level in enumerate(levels)}
        i += len(levels)

    beta = float(coefs[n_onehot])
    return {
        "intercept": float(glm.intercept_),
        "factors": factors,
        "log_density": {"coef": beta, "mean": float(scaler.mean_[0]), "scale": float(scaler.scale_[0])},
    }


def export(freq_model: RatingGLM, sev_model: RatingGLM, train: pd.DataFrame, path: Path) -> dict:
    """Write both GLMs plus the reference levels used for relativities."""
    X = glm_frame(train)
    weighted_mode = {f: str(train["Exposure"].groupby(X[f]).sum().idxmax()) for f in GLM_FACTORS}
    regions = sorted(train["Region"].astype(str).unique())
    brands = sorted(train["VehBrand"].astype(str).unique())
    table = {
        "frequency": _glm_terms(freq_model),
        "severity": _glm_terms(sev_model),
        "reference_levels": weighted_mode,
        "choices": {"Region": regions, "VehBrand": brands},
        "portfolio": {
            "claim_frequency": float(train["ClaimNb"].sum() / train["Exposure"].sum()),
            "avg_claim_amount": float(train["ClaimAmount"].sum() / train["ClaimNb"].sum()),
            "loss_cost": float(train["ClaimAmount"].sum() / train["Exposure"].sum()),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table, indent=1))
    return table


def score(terms: dict, df: pd.DataFrame) -> np.ndarray:
    """Predict from an exported rating table (frequency or severity block)."""
    X = glm_frame(df)
    eta = np.full(len(X), terms["intercept"])
    for name, levels in terms["factors"].items():
        eta += X[name].map(levels).fillna(0.0).to_numpy()
    d = terms["log_density"]
    eta += d["coef"] * (X["LogDensity"].to_numpy() - d["mean"]) / d["scale"]
    return np.exp(eta)


def relativities(terms: dict, reference: dict, factor: str) -> pd.Series:
    """Multiplier of each level relative to the most common level."""
    levels = terms["factors"][factor]
    base = levels[reference[factor]]
    return pd.Series({k: float(np.exp(v - base)) for k, v in levels.items()})
