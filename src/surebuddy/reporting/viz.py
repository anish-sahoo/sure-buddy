"""Shared plot style and the standard figures. Every function returns a Figure."""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

plt.rcParams.update(
    {
        "figure.figsize": (7, 4),
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.frameon": False,
    }
)


def system_bars(summary: pd.DataFrame, measures: list[str] | None = None) -> Figure:
    """Grouped bars: one group per measure, one bar per run. `summary` is evaluate.summarize()."""
    measures = measures or [m for m in summary.columns if not m.startswith("Judged")]
    runs = list(summary.index)
    width = 0.8 / len(runs)
    x = np.arange(len(measures))
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(measures) * len(runs) / 2), 4))
    for i, run in enumerate(runs):
        ax.bar(x + i * width, summary.loc[run, measures], width, label=run)
    ax.set_xticks(x + width * (len(runs) - 1) / 2, measures)
    ax.set_ylim(0, 1)
    ax.set_ylabel("score")
    ax.legend(ncols=min(len(runs), 4), loc="upper center", bbox_to_anchor=(0.5, 1.15))
    return fig


def per_query_delta(per_query: pd.DataFrame, baseline: str, system: str, measure: str) -> Figure:
    """Per-query difference (system minus baseline) on one measure, sorted."""
    wide = per_query[per_query["measure"] == measure].pivot(index="qid", columns="run", values="value")
    delta = (wide[system] - wide[baseline]).sort_values()
    fig, ax = plt.subplots(figsize=(max(6, 0.3 * len(delta)), 4))
    ax.bar(delta.index, delta.values, color=np.where(delta.values >= 0, "tab:green", "tab:red"))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel(f"Δ {measure}")
    ax.set_title(f"{system} vs {baseline}")
    ax.tick_params(axis="x", rotation=90)
    return fig


def confusion(matrix: list[list[int]], labels: list, xlabel: str, ylabel: str, title: str = "") -> Figure:
    cm = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)
    return fig


def training_curves(history: pd.DataFrame, x: str = "epoch") -> Figure:
    """One small panel per logged numeric column. Train/val pairs share a panel (train_loss + val_loss)."""
    cols = [c for c in history.select_dtypes("number").columns if c != x]
    groups: dict[str, list[str]] = {}
    for c in cols:
        key = c.split("_", 1)[1] if c.split("_", 1)[0] in {"train", "val", "dev", "test"} else c
        groups.setdefault(key, []).append(c)
    n = max(len(groups), 1)
    ncols = min(n, 3)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    xs = history.get(x, history.index)
    for ax, (key, members) in zip(axes.flat, groups.items(), strict=False):
        for c in members:
            ax.plot(xs, history[c], marker="o", markersize=3, label=c)
        ax.set_title(key)
        ax.set_xlabel(x)
        if len(members) > 1:
            ax.legend()
    for ax in list(axes.flat)[len(groups) :]:
        ax.axis("off")
    fig.tight_layout()
    return fig
