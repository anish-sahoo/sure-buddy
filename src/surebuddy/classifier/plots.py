"""Every training figure, drawn only from the files a training run saves.

scripts/train_classifier.py calls make_training_plots() after each epoch, and
`--replot <run_dir>` calls it on a finished run, so figures can be restyled for the
report without retraining. Each figure is saved as .png and .pdf in <run_dir>/plots/.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from ..reporting import viz
from ..reporting.run import save_fig
from .data import LABELS, SOURCES

PROB_COLS = [f"p_{name}" for name in LABELS]
CONTRA = LABELS.index("contradiction")


def predictions_path(run_dir: Path, epoch: int) -> Path:
    return run_dir / f"val_predictions_epoch{epoch}.csv"


def best_epoch(history: pd.DataFrame) -> int | None:
    """The trained epoch (1+) with the highest val macro F1; the one whose checkpoint is kept."""
    trained = history[history["epoch"] > 0].dropna(subset=["val_macro_f1"])
    return None if trained.empty else int(trained.loc[trained["val_macro_f1"].idxmax(), "epoch"])


def _models(run_dir: Path, history: pd.DataFrame) -> dict[str, tuple[str, pd.DataFrame]]:
    """slug -> (display name, validation predictions) for the zero-shot and best fine-tuned epochs."""
    models = {}
    if predictions_path(run_dir, 0).exists():
        models["zeroshot"] = ("zero-shot", pd.read_csv(predictions_path(run_dir, 0)))
    best = best_epoch(history) if "val_macro_f1" in history else None
    if best is not None:
        models["finetuned"] = (f"fine-tuned (epoch {best})", pd.read_csv(predictions_path(run_dir, best)))
    return models


def _predicted(df: pd.DataFrame) -> np.ndarray:
    return df[PROB_COLS].to_numpy().argmax(axis=1)


def _data_plots(run_dir: Path, plots: Path) -> None:
    summary = json.loads((run_dir / "data_summary.json").read_text())
    counts = pd.DataFrame(summary["label_counts"]).T[LABELS]
    save_fig(viz.grouped_bars(counts, "pairs"), plots, "label_counts")
    lengths = pd.read_csv(run_dir / "token_lengths.csv")
    save_fig(viz.length_hist(lengths, summary["max_length"]), plots, "token_lengths")


def _model_plots(models: dict[str, tuple[str, pd.DataFrame]], plots: Path) -> None:
    label_ids = list(range(len(LABELS)))
    per_class, per_source = {}, {}
    for slug, (name, df) in models.items():
        truth, pred = df["label"].to_numpy(), _predicted(df)
        cm = confusion_matrix(truth, pred, labels=label_ids, normalize="true")
        fig = viz.confusion(np.round(cm, 2), LABELS, "predicted", "true", name)
        save_fig(fig, plots, f"confusion_{slug}")
        per_class[name] = f1_score(truth, pred, labels=label_ids, average=None, zero_division=0)
        per_source[name] = {
            source: f1_score(truth[mask], pred[mask], labels=label_ids, average="macro", zero_division=0)
            for source in SOURCES
            if (mask := (df["source"] == source).to_numpy()).any()
        }

    save_fig(viz.grouped_bars(pd.DataFrame(per_class, index=LABELS), "F1", (0, 1.05)), plots, "per_class_f1")
    save_fig(viz.grouped_bars(pd.DataFrame(per_source), "macro F1", (0, 1.05)), plots, "per_source_f1")

    curves = {
        name: (df["label"].to_numpy() == CONTRA, df["p_contradiction"].to_numpy())
        for name, df in models.values()
    }
    save_fig(viz.pr_curves(curves, "contradiction vs rest"), plots, "pr_contradiction")
    save_fig(viz.reliability(curves, title="P(contradiction) calibration"), plots, "calibration")
    by_label = dict(models.values())
    save_fig(viz.score_by_label(by_label, LABELS, "p_contradiction"), plots, "score_by_label")


def make_training_plots(run_dir: Path) -> None:
    """Draw whatever the run has so far; safe to call mid-training."""
    run_dir = Path(run_dir)
    plots = run_dir / "plots"

    history = pd.read_csv(run_dir / "history.csv") if (run_dir / "history.csv").exists() else pd.DataFrame()
    if not history.empty:
        save_fig(viz.training_curves(history, "epoch"), plots, "history")

    if (run_dir / "steps.csv").exists():
        steps = pd.read_csv(run_dir / "steps.csv")
        save_fig(viz.step_curves(steps, "train_loss", twin="lr"), plots, "steps")
        save_fig(viz.step_curves(steps, "grad_norm"), plots, "grad_norm")

    if (run_dir / "data_summary.json").exists():
        _data_plots(run_dir, plots)

    models = _models(run_dir, history)
    if models:
        _model_plots(models, plots)
