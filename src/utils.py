"""Small shared helpers: output paths, JSON I/O and a consistent plot style."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open windows
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"


def save_json(obj, name: str) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=2))
    return path


def load_json(name: str):
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run the earlier task first (see README).")
    return json.loads(path.read_text())


def new_figure(width: float = 6.0, height: float = 2.4):
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt.subplots(figsize=(width, height), constrained_layout=True)


def save_figure(fig, name: str) -> Path:
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})  # byte-stable PDFs
    fig.savefig(path.with_suffix(".png"), dpi=150)  # quick preview copy
    plt.close(fig)
    return path
