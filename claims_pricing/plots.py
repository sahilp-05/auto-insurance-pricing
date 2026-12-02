"""Charts for the README. Two series colors, recessive axes, direct labels."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GLM_COLOR = "#257de0"
GBM_COLOR = "#f47230"
OBSERVED = "#b4b4b4"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def lift_chart(tables: dict[str, pd.DataFrame], ylabel: str, title: str, path: Path) -> None:
    colors = {"GLM": GLM_COLOR, "LightGBM": GBM_COLOR}
    fig, axes = plt.subplots(1, len(tables), figsize=(10, 3.8), sharey=True)
    for ax, (name, table) in zip(np.atleast_1d(axes), tables.items()):
        x = table.index.to_numpy()
        ax.bar(x, table["observed_rate"], width=0.72, color=OBSERVED, label="Observed")
        ax.plot(x, table["predicted_rate"], color=colors[name], lw=2, marker="o", ms=6,
                label="Predicted")
        ax.set_title(name)
        ax.set_xticks(x)
        ax.set_xlabel("Decile of predicted risk (1 = safest)")
        ax.legend(loc="upper left")
    np.atleast_1d(axes)[0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def lorenz_chart(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], path: Path) -> None:
    colors = {"GLM": GLM_COLOR, "LightGBM": GBM_COLOR}
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=OBSERVED, lw=1.5, ls="--", label="No ranking power")
    for name, (x, y, g) in curves.items():
        ax.plot(x, y, color=colors[name], lw=2, label=f"{name}  (Gini {g:.3f})")
    ax.set_xlabel("Share of policy years, safest first")
    ax.set_ylabel("Share of claims")
    ax.set_title("Ranking power on held out policies")
    ax.grid(axis="both")
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def relativity_chart(rels: dict[str, pd.Series], path: Path) -> None:
    fig, axes = plt.subplots(1, len(rels), figsize=(10, 3.6))
    for ax, (title, series) in zip(axes, rels.items()):
        x = np.arange(len(series))
        ax.bar(x, series.to_numpy(), width=0.72, color=GLM_COLOR)
        ax.axhline(1.0, color=TEXT, lw=1)
        ax.set_xticks(x, series.index, rotation=0)
        ax.set_title(title)
        for xi, v in zip(x, series.to_numpy()):
            ax.text(xi, v * 1.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=MUTED)
        ax.set_ylim(0, series.max() * 1.15)
    axes[0].set_ylabel("Claim frequency multiplier")
    fig.suptitle("GLM rating factors (1.00 = most common band)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def importance_chart(importance: pd.Series, path: Path) -> None:
    labels = {"BonusMalus": "Bonus malus level", "DrivAge": "Driver age", "Region": "Region",
              "LogDensity": "Population density", "VehBrand": "Vehicle brand",
              "VehAge": "Vehicle age", "VehPower": "Vehicle power", "VehGas": "Fuel type",
              "Area": "Area type"}
    importance = importance.rename(index=labels).sort_values()
    share = importance / importance.sum()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    y = np.arange(len(share))
    ax.barh(y, share.to_numpy(), height=0.7, color=GBM_COLOR)
    ax.set_yticks(y, share.index)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of total gain")
    ax.set_title("What drives claim frequency (LightGBM)")
    for yi, v in zip(y, share.to_numpy()):
        ax.text(v + 0.004, yi, f"{v:.0%}", va="center", fontsize=8, color=MUTED)
    fig.savefig(path)
    plt.close(fig)
