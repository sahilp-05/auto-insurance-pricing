"""Evaluation metrics used by pricing teams.

* Deviance measures how well predicted rates fit observed claims, with the right
  noise model for counts (Poisson) and amounts (Gamma).
* The Gini coefficient measures how well a model ranks risks from safest to
  riskiest, which is what matters when deciding who pays more.
* A lift table compares observed and predicted values by decile of predicted risk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_gamma_deviance, mean_poisson_deviance


def poisson_deviance(y_rate, pred_rate, exposure) -> float:
    return float(mean_poisson_deviance(y_rate, pred_rate, sample_weight=exposure))


def gamma_deviance(y, pred, weight) -> float:
    return float(mean_gamma_deviance(y, pred, sample_weight=weight))


def deviance_explained(model_dev: float, null_dev: float) -> float:
    """Share of the null model's deviance removed by the model (like an R squared)."""
    return 1.0 - model_dev / null_dev


def lorenz_curve(actual_loss, predicted_risk, exposure) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative share of exposure vs cumulative share of losses.

    Policies are ordered from lowest to highest predicted risk. A model with no
    ranking power traces the diagonal; a better model bows further below it.
    """
    actual_loss = np.asarray(actual_loss, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    order = np.argsort(np.asarray(predicted_risk, dtype=float), kind="mergesort")
    cum_exposure = np.cumsum(exposure[order]) / exposure.sum()
    cum_loss = np.cumsum(actual_loss[order]) / actual_loss.sum()
    return np.concatenate([[0.0], cum_exposure]), np.concatenate([[0.0], cum_loss])


def gini(actual_loss, predicted_risk, exposure) -> float:
    """Exposure weighted Gini: 1 minus twice the area under the Lorenz curve."""
    x, y = lorenz_curve(actual_loss, predicted_risk, exposure)
    return float(1.0 - 2.0 * np.trapezoid(y, x))


def lift_table(actual, predicted, exposure, n_bins: int = 10) -> pd.DataFrame:
    """Observed vs predicted rate per exposure by equal exposure bins of prediction.

    ``actual`` and ``predicted`` are totals per policy (claims or cost), not rates.
    """
    frame = pd.DataFrame({
        "actual": np.asarray(actual, dtype=float),
        "predicted": np.asarray(predicted, dtype=float),
        "exposure": np.asarray(exposure, dtype=float),
    })
    frame["rate"] = frame["predicted"] / frame["exposure"]
    frame = frame.sort_values("rate", kind="mergesort")
    cum = frame["exposure"].cumsum() / frame["exposure"].sum()
    frame["bin"] = np.minimum((cum * n_bins).clip(upper=n_bins - 1e-9).astype(int) + 1, n_bins)
    grouped = frame.groupby("bin").agg(actual=("actual", "sum"),
                                       predicted=("predicted", "sum"),
                                       exposure=("exposure", "sum"))
    grouped["observed_rate"] = grouped["actual"] / grouped["exposure"]
    grouped["predicted_rate"] = grouped["predicted"] / grouped["exposure"]
    return grouped
