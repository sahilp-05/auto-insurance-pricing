# Auto Insurance Claims Pricing

[![tests](https://github.com/sahilp-05/auto-insurance-pricing/actions/workflows/tests.yml/badge.svg)](https://github.com/sahilp-05/auto-insurance-pricing/actions/workflows/tests.yml)

Predicting how often drivers file claims and how much those claims cost, using 677,991 real auto insurance policies, then turning the model into a rate table and a live premium calculator.

**[Try the live calculator](https://sahilp-05.github.io/auto-insurance-pricing/)**

![Loss cost calculator](figures/calculator.png)

## The question

Every auto insurer has to answer the same question for every policy it writes: how much will this driver cost us in claims next year? The standard actuarial answer splits that into two models:

* **Frequency**: how many claims per year of coverage
* **Severity**: how much each claim costs

Multiply them and you get the **expected loss cost** (the pure premium), the number a real premium is built on before expenses and profit are added.

This project builds both models two ways, a GLM like the ones insurers file with regulators and a gradient boosted model, and compares them on policies the models never saw.

## Data

[freMTPL2](https://github.com/dutangc/CASdatasets) from the CASdatasets collection: French motor liability insurance policies with each policy's years of coverage, claim count, claim amounts, and rating variables (driver age, vehicle age and power, brand, fuel, region, population density and the French bonus malus claims history score).

| | |
|---|---|
| Policies | 677,991 |
| Policy years of exposure | 358,343 |
| Claims with a recorded cost | 26,405 |
| Claims per policy year | 7.4% |

Cleaning follows the conventions in the actuarial literature for this data: claim counts are capped at 4, exposure at one year, a policy's total claim cost at €200,000, and claim counts with no recorded cost are dropped so the two tables agree. Policies are split 80/20 into training and held out test sets.

## Approach

| | GLM | LightGBM |
|---|---|---|
| Frequency | Poisson GLM, exposure weighted | Poisson objective, exposure weighted, early stopping |
| Severity | Gamma GLM, weighted by claim count | Gamma objective, weighted by claim count |
| Features | Banded rating factors (driver age bands, bonus malus bands, ...) plus log density | Raw values, the model finds its own splits |

The GLM's coefficients are exported to a plain rating table ([docs/model.json](docs/model.json)), the same multiplier per band format an insurer files. A test confirms the table reproduces the GLM's predictions exactly, and the calculator page scores drivers in the browser from that same file.

## Results (held out test set, 135,599 policies)

**Claim frequency**

| Model | Deviance explained | Gini | Predicted vs observed claims |
|---|---|---|---|
| Constant rate | 0.0% | 0.00 | 5,300 vs 5,234 |
| Poisson GLM | 4.7% | 0.290 | 5,306 vs 5,234 |
| LightGBM | **6.1%** | **0.320** | 5,312 vs 5,234 |

**Expected loss cost (frequency x severity)**

| Model | Gini | Predicted vs observed total cost |
|---|---|---|
| GLM | 0.347 | €10.43M vs €10.18M (+2.5%) |
| LightGBM | **0.371** | €10.24M vs €10.18M (+0.6%) |

Deviance explained looks small because individual claims are mostly luck; what matters for pricing is ranking (Gini) and getting the totals right. Both models land within 3% of the actual total cost on unseen policies.

![Claim frequency lift](figures/frequency_lift.png)

Sorting test policies into ten equal groups by predicted risk, the riskiest tenth files claims at **5.3 times** (GLM) to **6.7 times** (LightGBM) the rate of the safest tenth, and both models track the observed rate closely across the whole range.

![Lorenz curves](figures/lorenz_frequency.png)

## What the models learned

![GLM rating factors](figures/glm_relativities.png)

* **Claims history dominates.** Drivers at the worst bonus malus levels claim almost **9 times** as often as drivers with a perfect record, and bonus malus accounts for about half of LightGBM's total gain.
* **Age matters less than you would think once history is known.** Young drivers already carry high bonus malus scores, so after controlling for history the age curve is fairly flat apart from the youngest band. Reading coefficients without that context would be misleading.
* **Claim size is close to unpredictable from these variables.** Both severity models barely beat a flat average (under 0.5% of deviance explained), and LightGBM stopped after 10 trees because nothing more generalized. Almost all of the pricing signal is in frequency.
* **The tradeoff is real.** LightGBM ranks risks better (Gini 0.320 vs 0.290), but the GLM is a transparent table of multipliers that can be filed, audited and explained to a customer. A common middle ground is to use the boosted model to find interactions and missing bands, then bring them back into the GLM.

![LightGBM feature importance](figures/feature_importance.png)

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py   # downloads the data (about 9 MB), trains, evaluates, writes results and charts (about 20 seconds)
pytest                   # unit tests, no download needed
```

Then open `docs/index.html` through any static server (for example `python -m http.server -d docs`) to use the calculator locally.

## Project layout

```
claims_pricing/
  data.py          download, join and clean the policy and claim tables
  features.py      banded rating factors for the GLM, raw features for LightGBM
  models.py        Poisson and Gamma GLMs, LightGBM with early stopping
  metrics.py       deviance, Gini, Lorenz curve, lift tables
  rating_table.py  export the GLMs to a rate table and score from it
  plots.py         charts
run_pipeline.py    end to end training and evaluation
results/           metrics.json and CSV outputs
figures/           charts used in this README
docs/              live calculator (GitHub Pages) and the exported rate table
tests/             pytest suite, runs in CI on every push
```

## Credits

Data: Dutang, C. and Charpentier, A., *CASdatasets: Insurance Datasets* (GPL 2 or later). The data is downloaded at run time and not redistributed here. Cleaning conventions follow Noll, Salzmann and Wuthrich (2018), *Case Study: French Motor Third Party Liability Claims*.
