"""Frequency and severity models.

Frequency (claims per policy year)
    * Poisson GLM on banded rating factors, weighted by exposure
    * LightGBM with a Poisson objective, weighted by exposure

Severity (average cost per claim)
    * Gamma GLM on the same rating factors, weighted by claim count
    * LightGBM with a Gamma objective, weighted by claim count

Expected annual loss cost (the pure premium) = frequency x severity.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import GBM_CATEGORICAL, GLM_FACTORS, GLM_NUMERIC, gbm_frame, glm_frame

SEED = 42


def _glm_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("factors", OneHotEncoder(handle_unknown="ignore", sparse_output=False), GLM_FACTORS),
        ("numeric", StandardScaler(), GLM_NUMERIC),
    ])


@dataclass
class RatingGLM:
    """A fitted GLM that takes the raw policy table and bands it on the way in."""

    pipeline: Pipeline

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(glm_frame(df))


def fit_frequency_glm(df: pd.DataFrame, alpha: float = 1e-4) -> RatingGLM:
    pipe = Pipeline([
        ("prep", _glm_preprocessor()),
        ("glm", PoissonRegressor(alpha=alpha, max_iter=1000)),
    ])
    pipe.fit(glm_frame(df), df["Frequency"], glm__sample_weight=df["Exposure"])
    return RatingGLM(pipe)


def fit_severity_glm(df: pd.DataFrame, alpha: float = 1e-2) -> RatingGLM:
    claims = df[df["ClaimNb"] > 0]
    pipe = Pipeline([
        ("prep", _glm_preprocessor()),
        ("glm", GammaRegressor(alpha=alpha, max_iter=1000)),
    ])
    pipe.fit(glm_frame(claims), claims["AvgClaimAmount"], glm__sample_weight=claims["ClaimNb"])
    return RatingGLM(pipe)


@dataclass
class BoostedModel:
    booster: lgb.Booster
    categories: dict[str, list[str]]

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        X = gbm_frame(df)
        for col, cats in self.categories.items():
            X[col] = pd.Categorical(X[col].astype(str), categories=cats)
        return X

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self.frame(df), num_iteration=self.booster.best_iteration)


def _fit_boosted(df: pd.DataFrame, target: str, weight: str, objective: str,
                 params: dict) -> BoostedModel:
    train, valid = train_test_split(df, test_size=0.15, random_state=SEED)
    categories = {c: sorted(df[c].astype(str).unique()) for c in GBM_CATEGORICAL}
    shell = BoostedModel(booster=None, categories=categories)  # type: ignore[arg-type]
    dtrain = lgb.Dataset(shell.frame(train), train[target], weight=train[weight])
    dvalid = lgb.Dataset(shell.frame(valid), valid[target], weight=valid[weight], reference=dtrain)
    full_params = {
        "objective": objective,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_data_in_leaf": 500,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": SEED,
        "verbose": -1,
        **params,
    }
    booster = lgb.train(
        full_params, dtrain, num_boost_round=3000, valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return BoostedModel(booster=booster, categories=categories)


def fit_frequency_gbm(df: pd.DataFrame) -> BoostedModel:
    return _fit_boosted(df, "Frequency", "Exposure", "poisson", {})


def fit_severity_gbm(df: pd.DataFrame) -> BoostedModel:
    claims = df[df["ClaimNb"] > 0]
    return _fit_boosted(claims, "AvgClaimAmount", "ClaimNb", "gamma",
                        {"min_data_in_leaf": 200, "num_leaves": 15})
