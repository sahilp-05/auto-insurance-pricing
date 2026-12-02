"""Train, evaluate and export the claim frequency and severity models.

    python run_pipeline.py

Downloads the data on first run (about 9 MB), then writes
results/metrics.json, results/*.csv, figures/*.png and docs/model.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from claims_pricing import data, metrics, models, plots, rating_table
from claims_pricing.features import GBM_FEATURES

ROOT = Path(__file__).resolve().parent
RESULTS, FIGURES, DOCS = ROOT / "results", ROOT / "figures", ROOT / "docs"


def main() -> None:
    start = time.time()
    for d in (RESULTS, FIGURES, DOCS):
        d.mkdir(exist_ok=True)

    df = data.load_clean()
    train, test = train_test_split(df, test_size=0.2, random_state=models.SEED)
    print(f"{len(df):,} policies | train {len(train):,} | test {len(test):,}")

    # ---------------- Frequency ----------------
    freq_glm = models.fit_frequency_glm(train)
    freq_gbm = models.fit_frequency_gbm(train)
    base_rate = train["ClaimNb"].sum() / train["Exposure"].sum()

    preds_freq = {
        "Constant rate": np.full(len(test), base_rate),
        "GLM": freq_glm.predict(test),
        "LightGBM": freq_gbm.predict(test),
    }
    null_dev = metrics.poisson_deviance(test["Frequency"], preds_freq["Constant rate"], test["Exposure"])
    freq_rows = []
    for name, p in preds_freq.items():
        dev = metrics.poisson_deviance(test["Frequency"], p, test["Exposure"])
        freq_rows.append({
            "model": name,
            "poisson_deviance": dev,
            "deviance_explained": metrics.deviance_explained(dev, null_dev),
            "gini": metrics.gini(test["ClaimNb"], p, test["Exposure"]),
            "predicted_claims": float((p * test["Exposure"]).sum()),
            "observed_claims": float(test["ClaimNb"].sum()),
        })
    freq_table = pd.DataFrame(freq_rows)

    # ---------------- Severity ----------------
    sev_glm = models.fit_severity_glm(train)
    sev_gbm = models.fit_severity_gbm(train)
    test_claims = test[test["ClaimNb"] > 0]
    base_sev = train["ClaimAmount"].sum() / train["ClaimNb"].sum()
    preds_sev = {
        "Constant": np.full(len(test_claims), base_sev),
        "GLM": sev_glm.predict(test_claims),
        "LightGBM": sev_gbm.predict(test_claims),
    }
    null_gdev = metrics.gamma_deviance(test_claims["AvgClaimAmount"], preds_sev["Constant"], test_claims["ClaimNb"])
    sev_rows = []
    for name, p in preds_sev.items():
        dev = metrics.gamma_deviance(test_claims["AvgClaimAmount"], p, test_claims["ClaimNb"])
        sev_rows.append({
            "model": name,
            "gamma_deviance": dev,
            "deviance_explained": metrics.deviance_explained(dev, null_gdev),
            "mean_predicted": float(np.average(p, weights=test_claims["ClaimNb"])),
            "mean_observed": float(np.average(test_claims["AvgClaimAmount"], weights=test_claims["ClaimNb"])),
        })
    sev_table = pd.DataFrame(sev_rows)

    # ---------------- Pure premium ----------------
    pp_rows, pp_lift, lorenz = [], {}, {}
    combos = {
        "GLM": (preds_freq["GLM"], sev_glm.predict(test)),
        "LightGBM": (preds_freq["LightGBM"], sev_gbm.predict(test)),
    }
    observed_cost = test["ClaimAmount"].to_numpy()
    for name, (f, s) in combos.items():
        expected_cost = f * s * test["Exposure"].to_numpy()
        pp_rows.append({
            "model": name,
            "gini": metrics.gini(observed_cost, f * s, test["Exposure"]),
            "predicted_total_cost": float(expected_cost.sum()),
            "observed_total_cost": float(observed_cost.sum()),
            "predicted_to_observed": float(expected_cost.sum() / observed_cost.sum()),
        })
        pp_lift[name] = metrics.lift_table(observed_cost, expected_cost, test["Exposure"])
    pp_table = pd.DataFrame(pp_rows)

    freq_lift = {}
    for name in ("GLM", "LightGBM"):
        p = preds_freq[name]
        freq_lift[name] = metrics.lift_table(test["ClaimNb"], p * test["Exposure"], test["Exposure"])
        x, y = metrics.lorenz_curve(test["ClaimNb"], p, test["Exposure"])
        lorenz[name] = (x, y, metrics.gini(test["ClaimNb"], p, test["Exposure"]))

    # ---------------- Rating table export ----------------
    table = rating_table.export(freq_glm, sev_glm, train, DOCS / "model.json")
    check = rating_table.score(table["frequency"], test)
    max_gap = float(np.max(np.abs(check - preds_freq["GLM"]) / preds_freq["GLM"]))
    assert max_gap < 1e-9, f"exported rating table drifted from the GLM ({max_gap})"

    ref = table["reference_levels"]
    rels = {
        "Driver age": rating_table.relativities(table["frequency"], ref, "DriverAge"),
        "Bonus malus level": rating_table.relativities(table["frequency"], ref, "BonusMalus"),
    }
    rels["Driver age"] = rels["Driver age"].reindex(
        ["18-20", "21-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71+"])
    rels["Bonus malus level"] = rels["Bonus malus level"].reindex(
        ["50", "51-60", "61-75", "76-90", "91-100", "101-120", "121+"])

    importance = pd.Series(freq_gbm.booster.feature_importance("gain"), index=GBM_FEATURES)

    # ---------------- Save ----------------
    plots.lift_chart(freq_lift, "Claims per policy year", "Claim frequency lift on held out policies",
                     FIGURES / "frequency_lift.png")
    plots.lift_chart(pp_lift, "Claim cost per policy year (EUR)",
                     "Expected loss cost lift on held out policies", FIGURES / "loss_cost_lift.png")
    plots.lorenz_chart(lorenz, FIGURES / "lorenz_frequency.png")
    plots.relativity_chart(rels, FIGURES / "glm_relativities.png")
    plots.importance_chart(importance, FIGURES / "feature_importance.png")

    freq_table.to_csv(RESULTS / "frequency_models.csv", index=False)
    sev_table.to_csv(RESULTS / "severity_models.csv", index=False)
    pp_table.to_csv(RESULTS / "loss_cost_models.csv", index=False)
    for name, t in freq_lift.items():
        t.to_csv(RESULTS / f"frequency_lift_{name.lower()}.csv")
    for name, t in pp_lift.items():
        t.to_csv(RESULTS / f"loss_cost_lift_{name.lower()}.csv")
    pd.DataFrame(rels).to_csv(RESULTS / "glm_relativities.csv")

    summary = {
        "policies": int(len(df)),
        "policy_years": float(df["Exposure"].sum()),
        "claims": int(df["ClaimNb"].sum()),
        "train_policies": int(len(train)),
        "test_policies": int(len(test)),
        "portfolio_claim_frequency": float(df["ClaimNb"].sum() / df["Exposure"].sum()),
        "gbm_frequency_trees": int(freq_gbm.booster.best_iteration),
        "gbm_severity_trees": int(sev_gbm.booster.best_iteration),
        "frequency": freq_table.to_dict(orient="records"),
        "severity": sev_table.to_dict(orient="records"),
        "loss_cost": pp_table.to_dict(orient="records"),
        "runtime_seconds": round(time.time() - start, 1),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
