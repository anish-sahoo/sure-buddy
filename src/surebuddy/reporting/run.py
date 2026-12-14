"""Per-run output folders for plots, metrics and training history.

Every script run gets outputs/<script>/<timestamp>_<name>/ with:
    config.json   the CFG it ran with (no secrets)
    history.csv   rows added with run.log(...), e.g. one per epoch
    <table>.csv   rows added with run.log(table=..., ...), e.g. per-step training logs
    plots/        figures saved with run.save_fig(...) or run.plot_history(), as .png and .pdf
    *.json        anything saved with run.save_json(...)
outputs/latest/<script> always points at the newest run of that script.
outputs/ is gitignored; copy the figures you want to keep into the report.
"""

import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..config import CFG
from ..schema import dump_json
from . import viz


def save_fig(fig: Figure, plots_dir: Path, name: str) -> Path:
    """Write <name>.png, plus a vector .pdf for the report, and close the figure. Returns the png path."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    path = plots_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return path


class Run:
    def __init__(self, script: str, name: str = "", extra_config: dict | None = None):
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.dir = CFG.paths.outputs / script / (f"{stamp}_{name}" if name else stamp)
        self.plots = self.dir / "plots"
        self.plots.mkdir(parents=True, exist_ok=True)
        self.history: list[dict] = []
        self.tables: dict[str, list[dict]] = {"history": self.history}
        dump_json(self.dir / "config.json", {**CFG.model_dump(mode="json"), **(extra_config or {})})
        self._link_latest(script)

    def _link_latest(self, script: str) -> None:
        link = CFG.paths.outputs / "latest" / script
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(self.dir, link.parent))

    def log(self, table: str = "history", /, **values) -> None:
        """Add one row (e.g. epoch=3, train_loss=0.41) to <table>.csv; history.csv by default.

        `table` is positional-only, so a logged value can itself be called "table".
        """
        rows = self.tables.setdefault(table, [])
        rows.append(values)
        pd.DataFrame(rows).to_csv(self.dir / f"{table}.csv", index=False)

    def plot_history(self, x: str = "epoch") -> Path:
        """Redraw every logged metric against x into plots/history.png. Safe to call every epoch."""
        fig = viz.training_curves(pd.DataFrame(self.history), x)
        return self.save_fig(fig, "history")

    def save_fig(self, fig: Figure, name: str) -> Path:
        return save_fig(fig, self.plots, name)

    def save_json(self, name: str, obj: object) -> Path:
        path = self.dir / f"{name}.json"
        dump_json(path, obj)
        return path

    def save_text(self, name: str, text: str) -> Path:
        path = self.dir / name
        path.write_text(text)
        return path

    def save_table(self, name: str, df: pd.DataFrame) -> Path:
        path = self.dir / f"{name}.csv"
        df.to_csv(path)
        return path
