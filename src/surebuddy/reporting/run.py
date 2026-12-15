import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..config import CFG
from ..schema import dump_json


def save_fig(fig: Figure, plots_dir: Path, name: str) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    path = plots_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


class Run:
    def __init__(self, script: str, name: str = "", extra_config: dict | None = None):
        self.script = script
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
        self.dir = CFG.paths.outputs / script / (f"{stamp}_{name}" if name else stamp)
        self.plots = self.dir / "plots"
        self.plots.mkdir(parents=True, exist_ok=True)
        self.tables: dict[str, list[dict]] = {}
        dump_json(self.dir / "config.json", {**CFG.model_dump(mode="json"), **(extra_config or {})})

    def link_latest(self) -> None:
        link = CFG.paths.outputs / "latest" / self.script
        link.parent.mkdir(parents=True, exist_ok=True)
        pending = self.dir / ".latest"
        pending.symlink_to(os.path.relpath(self.dir, link.parent))
        pending.replace(link)

    def log(self, table: str = "history", /, **values) -> None:
        rows = self.tables.setdefault(table, [])
        rows.append(values)
        pd.DataFrame(rows).to_csv(self.dir / f"{table}.csv", index=False)

    def save_fig(self, fig: Figure, name: str) -> None:
        save_fig(fig, self.plots, name)

    def save_json(self, name: str, obj: object) -> None:
        dump_json(self.dir / f"{name}.json", obj)

    def save_table(self, name: str, df: pd.DataFrame) -> None:
        df.to_csv(self.dir / f"{name}.csv")
