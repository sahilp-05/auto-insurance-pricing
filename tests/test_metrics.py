import numpy as np
import pytest

from claims_pricing.metrics import deviance_explained, gini, lift_table, lorenz_curve


def test_random_ranking_has_zero_gini():
    rng = np.random.default_rng(0)
    loss = rng.poisson(0.1, 200_000).astype(float)
    assert abs(gini(loss, rng.random(200_000), np.ones(200_000))) < 0.02


def test_perfect_ranking_beats_reversed_ranking():
    loss = np.array([0, 0, 0, 1, 2, 5], dtype=float)
    exposure = np.ones_like(loss)
    assert gini(loss, loss, exposure) > 0.5
    assert gini(loss, -loss, exposure) < 0


def test_lorenz_curve_ends_at_one():
    x, y = lorenz_curve([1, 2, 3], [3, 2, 1], [1, 1, 1])
    assert x[0] == y[0] == 0 and x[-1] == pytest.approx(1) and y[-1] == pytest.approx(1)


def test_lift_table_preserves_totals():
    rng = np.random.default_rng(1)
    actual, pred, expo = rng.poisson(0.2, 1000), rng.random(1000), rng.uniform(0.1, 1, 1000)
    table = lift_table(actual, pred, expo, n_bins=10)
    assert len(table) == 10
    assert table["actual"].sum() == pytest.approx(actual.sum())
    assert table["exposure"].sum() == pytest.approx(expo.sum())
    assert table["predicted_rate"].is_monotonic_increasing


def test_deviance_explained():
    assert deviance_explained(0.9, 1.0) == pytest.approx(0.1)
