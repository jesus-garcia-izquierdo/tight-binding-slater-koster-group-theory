"""
plotting.py -- A single, consistent visual style for every figure of the repo.

Design choices: thin 2 px-equivalent lines, recessive grid, text always in
neutral ink (never in series colour), a fixed categorical order
(blue -> orange -> aqua) so that "numerical", "analytical" and "reference"
keep the same colour in every figure.
"""

from __future__ import annotations

import os
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # headless backend: scripts run on servers and in CI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]  # fixed categorical order
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "legend.frameon": False,
        "mathtext.fontset": "cm",
    })


def band_axes(ax, kdist: np.ndarray, ticks: Sequence[tuple[float, str]], ylabel: str = r"$\varepsilon$ (eV)"):
    ax.set_xlim(kdist[0], kdist[-1])
    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([t[1] for t in ticks])
    for x, _ in ticks:
        ax.axvline(x, color=GRID, lw=0.8, zorder=0)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def plot_bands(ax, kdist, energies, color: str = SERIES[0], label: str | None = None, **kw):
    for n in range(energies.shape[1]):
        ax.plot(kdist, energies[:, n], color=color, label=label if n == 0 else None, **kw)


def save(fig, name: str) -> str:
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"[saved] {os.path.relpath(path)}")
    return path
