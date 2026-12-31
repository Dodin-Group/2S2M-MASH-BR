"""Paths, typography and output shared by the convergence plots."""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plotters"))
from display import latex_style


def load(name):
    root = Path(os.getenv("MASH_BR_RUN_ROOT", ROOT))
    with np.load(root / "output/paper/derived" / f"{name}.npz") as data:
        return dict(data)


def save(fig, name):
    root = Path(os.getenv("MASH_BR_RUN_ROOT", ROOT))
    out = Path(os.getenv("FIGURE_OUTPUT_DIR", root / "output/paper/figures"))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


def setup_style(compact=False):
    # The single-panel S2 figure uses 82% of the standard text size.
    scale = 0.82 if compact else 1.0
    latex_style({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 10 * scale,
        "axes.labelsize": 12 * scale,
        "axes.titlesize": 14,
        "legend.fontsize": 8 * scale if compact else 9,
        "xtick.labelsize": 10 * scale if compact else 11,
        "ytick.labelsize": 10 * scale if compact else 11,
        "axes.linewidth": 0.8 if compact else 0.9,
        "pdf.fonttype": 42,
    })


def legend(axis):
    box = axis.legend(
        loc="lower right", bbox_to_anchor=(0.985, 0.025), fancybox=True,
        framealpha=1, facecolor="white", edgecolor="0.82", borderpad=0.45,
        labelspacing=0.25, handlelength=2, handletextpad=0.65,
    )
    box.get_frame().set_linewidth(0.8)


def finish_panels(fig, axes, sharey=False):
    for axis, label in zip(axes, ("a)", "b)")):
        axis.tick_params(direction="in", top=True, right=True, length=4, width=0.9)
        offset = -0.075 if sharey and label == "b)" else -0.125
        axis.text(offset, 1.04, label, transform=axis.transAxes, va="bottom", fontsize=15)
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.18, top=0.86,
                        wspace=0.08 if sharey else 0.32)
