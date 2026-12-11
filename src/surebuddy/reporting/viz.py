"""Shared plot style and the standard figures. Every function returns a Figure."""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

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
    ax.imshow(cm, cmap="Blues", vmin=0)  # color scale from 0, so the text-color threshold below matches it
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
        if pd.api.types.is_integer_dtype(xs):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(members) > 1:
            ax.legend()
    for ax in list(axes.flat)[len(groups) :]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def step_curves(steps: pd.DataFrame, y: str, x: str = "step", smooth: float = 0.9, twin: str = "") -> Figure:
    """Noisy per-step values (faint) with an exponential moving average on top.

    `twin` adds a second column on a right-hand axis, e.g. the learning rate next to the loss.
    """
    fig, ax = plt.subplots()
    ax.plot(steps[x], steps[y], color="tab:blue", alpha=0.3, linewidth=1, label=y)
    ax.plot(steps[x], steps[y].ewm(alpha=1 - smooth).mean(), color="tab:blue", label=f"{y} (smoothed)")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    handles, labels = ax.get_legend_handles_labels()
    if twin:
        right = ax.twinx()
        right.plot(steps[x], steps[twin], color="tab:orange", linestyle="--", label=twin)
        right.set_ylabel(twin)
        right.grid(False)
        right.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        more = right.get_legend_handles_labels()
        handles, labels = handles + more[0], labels + more[1]
    ax.legend(handles, labels, loc="upper right")
    return fig


def grouped_bars(df: pd.DataFrame, ylabel: str, ylim: tuple[float, float] | None = None) -> Figure:
    """One group per row of `df`, one bar per column, with the value printed on each bar."""
    groups, series = list(df.index), list(df.columns)
    width = 0.8 / len(series)
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(groups) * len(series) / 2 + 2), 4))
    for i, name in enumerate(series):
        bars = ax.bar(x + i * width, df[name], width, label=str(name))
        ax.bar_label(bars, fmt="%.2f" if df[name].dtype.kind == "f" else "%d", fontsize=8)
    ax.set_xticks(x + width * (len(series) - 1) / 2, [str(g) for g in groups])
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.legend(ncols=min(len(series), 4), loc="upper center", bbox_to_anchor=(0.5, 1.15))
    return fig


def length_hist(lengths: pd.DataFrame, max_length: int, by: str = "source") -> Figure:
    """Token-length histograms per group, with the truncation limit marked."""
    fig, ax = plt.subplots()
    bins = np.linspace(0, max(lengths["length"].max(), max_length) * 1.05, 50)
    for name, group in lengths.groupby(by):
        cut = (group["length"] > max_length).mean()
        ax.hist(group["length"], bins=bins, alpha=0.5, label=f"{name} ({cut:.0%} truncated)")
    ax.axvline(max_length, color="black", linestyle="--", linewidth=1, label=f"max_length = {max_length}")
    ax.set_xlabel("tokens per pair")
    ax.set_ylabel("pairs")
    ax.legend()
    return fig


def pr_curves(curves: dict[str, tuple[np.ndarray, np.ndarray]], title: str = "") -> Figure:
    """Precision-recall curve per model. `curves` maps name -> (binary truth, score)."""
    from sklearn.metrics import average_precision_score, precision_recall_curve

    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, (truth, score) in curves.items():
        precision, recall, _ = precision_recall_curve(truth, score)
        ap = average_precision_score(truth, score)
        ax.plot(recall, precision, label=f"{name} (AP {ap:.3f})")
    base_rate = np.mean(next(iter(curves.values()))[0]) if curves else 0
    ax.axhline(base_rate, color="gray", linestyle=":", linewidth=1, label=f"base rate {base_rate:.2f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    return fig


def reliability(curves: dict[str, tuple[np.ndarray, np.ndarray]], bins: int = 10, title: str = "") -> Figure:
    """Reliability diagram per model, with expected calibration error (ECE) in the legend.

    `curves` maps name -> (binary truth, predicted probability).
    """
    edges = np.linspace(0, 1, bins + 1)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1, label="perfect calibration")
    for name, (truth, prob) in curves.items():
        which = np.clip(np.digitize(prob, edges[1:-1]), 0, bins - 1)
        mean_p, freq, ece = [], [], 0.0
        for b in range(bins):
            mask = which == b
            if mask.any():
                mean_p.append(prob[mask].mean())
                freq.append(truth[mask].mean())
                ece += mask.mean() * abs(freq[-1] - mean_p[-1])
        ax.plot(mean_p, freq, marker="o", markersize=4, label=f"{name} (ECE {ece:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_title(title)
    ax.legend(loc="upper left")
    return fig


def score_by_label(models: dict[str, pd.DataFrame], labels: list[str], score: str, title: str = "") -> Figure:
    """Box plot of `score` for each true label, one panel per model.

    Each DataFrame needs a `label` column (index into `labels`) and the `score` column.
    """
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.5), sharey=True, squeeze=False)
    for ax, (name, df) in zip(axes.flat, models.items(), strict=True):
        data = [df.loc[df["label"] == i, score] for i in range(len(labels))]
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.set_title(name)
        ax.set_xlabel("true label")
    axes.flat[0].set_ylabel(score)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
