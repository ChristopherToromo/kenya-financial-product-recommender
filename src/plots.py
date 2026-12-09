"""Report figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from src import config

BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, INK, INK2 = "#9c9c9c", "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "lines.linewidth": 2, "legend.frameon": False,
})


def _save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / name)
    plt.close(fig)


def adoption(share: pd.Series, fname="01_product_adoption.png"):
    s = share.sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(s) + 1.1))
    ax.barh(s.index, s.values * 100, color=BLUE, height=0.62)
    for i, v in enumerate(s.values):
        ax.text(v * 100 + 1, i, f"{v:.0%}", va="center", fontsize=8, color=INK2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Kenyan adults using the product (%), survey-weighted")
    ax.set_title("Product catalogue: who uses what, 2024")
    ax.grid(axis="y", visible=False)
    _save(fig, fname)


def lift_heatmap(lift: pd.DataFrame, fname="02_co_holding_lift.png"):
    """Lift = P(uses column | uses row) / P(uses column). Above 1: often held together."""
    cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#f4f4f4", BLUE])
    v = np.log2(lift.clip(lower=1 / 8, upper=8))
    np.fill_diagonal(v.values, np.nan)
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    ax.grid(False)
    im = ax.imshow(v, cmap=cmap, norm=TwoSlopeNorm(0, -3, 3))
    short = [c.split(" (")[0] for c in lift.columns]
    ax.set_xticks(range(len(short)), short, rotation=50, ha="right", fontsize=8)
    ax.set_yticks(range(len(short)), short, fontsize=8)
    for i in range(len(short)):
        for j in range(len(short)):
            if i != j:
                ax.text(j, i, f"{lift.iat[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v.iat[i, j]) > 2 else INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.7, ticks=[-3, -2, -1, 0, 1, 2, 3])
    cb.ax.set_yticklabels(["1/8", "1/4", "1/2", "1", "2", "4", "8"], fontsize=8)
    cb.set_label("Lift (log scale)", color=INK2)
    ax.set_xlabel("...are this many times as likely to also use")
    ax.set_ylabel("Adults who use")
    ax.set_title("Which products go together (lift)")
    _save(fig, fname)


def model_comparison(t: pd.DataFrame, fname="03_model_comparison.png"):
    t = t.iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.barh(y + 0.2, t[f"hit_rate@{config.K}"] * 100, height=0.38, color=BLUE, label=f"Hidden product in top {config.K}")
    ax.barh(y - 0.2, t["hit_rate@1"] * 100, height=0.38, color=ORANGE, label="Hidden product ranked first")
    for i, (a, b) in enumerate(zip(t[f"hit_rate@{config.K}"], t["hit_rate@1"])):
        ax.text(a * 100 + 1, i + 0.2, f"{a:.0%}", va="center", fontsize=8, color=INK2)
        ax.text(b * 100 + 1, i - 0.2, f"{b:.0%}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, t.index)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Test adults (%), leave-one-out")
    ax.set_title("The hybrid ranker finds the hidden product most often")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2, fontsize=8)
    ax.grid(axis="y", visible=False)
    _save(fig, fname)


def by_basket(t: pd.DataFrame, fname="04_hit_rate_by_basket_size.png"):
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for col, color in zip(t.columns, [BLUE, ORANGE, GREEN, YELLOW, GREY]):
        ax.plot(t.index.astype(str), t[col] * 100, color=color, marker="o", markersize=6, label=col)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Other products the adult already holds (besides mobile money)")
    ax.set_ylabel(f"Hit rate @{config.K} (%)")
    ax.set_title("Accuracy by how much we know about the customer")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, fname)


def next_product(t: pd.Series, fname="05_next_best_product.png"):
    t = t.sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 0.34 * len(t) + 1.1))
    ax.barh(t.index, t.values / 1e6, color=GREEN, height=0.62)
    for i, v in enumerate(t.values):
        ax.text(v / 1e6 + 0.05, i, f"{v / 1e6:.1f}M", va="center", fontsize=8, color=INK2)
    ax.set_xlim(0, t.max() / 1e6 * 1.18)
    ax.set_xlabel("Adults for whom it is the #1 recommendation (millions)")
    ax.set_title("What to offer next, across Kenya")
    ax.grid(axis="y", visible=False)
    _save(fig, fname)


def importance(imp: pd.Series, fname="06_ranker_importance.png", top=12):
    imp = imp.sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(6.0, 0.32 * len(imp) + 1.1))
    ax.barh(imp.index, imp.values / imp.sum() * 100, color=BLUE, height=0.62)
    ax.set_xlabel("Share of total split gain (%)")
    ax.set_title("What the hybrid ranker relies on")
    ax.grid(axis="y", visible=False)
    _save(fig, fname)


def fairness(t: pd.DataFrame, fname="07_hit_rate_by_group.png"):
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.0, 0.32 * len(t) + 1.2))
    ax.errorbar(t["hit"] * 100, range(len(t)), xerr=[(t["hit"] - t["lo"]) * 100, (t["hi"] - t["hit"]) * 100],
                fmt="o", color=BLUE, ecolor=GREY, elinewidth=1.5, capsize=0, markersize=7)
    ax.set_yticks(range(len(t)), t.index)
    ax.set_xlabel(f"Hit rate @{config.K} (%), 95% bootstrap CI")
    ax.set_title("Hybrid ranker accuracy by group (test adults)")
    ax.grid(axis="y", visible=False)
    _save(fig, fname)
