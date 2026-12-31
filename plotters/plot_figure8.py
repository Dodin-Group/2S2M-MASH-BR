#!/usr/bin/env python3
"""Render Figure 8 from the six pairwise operator distances computed in Julia."""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from display import latex_style


def setup_style() -> None:
    latex_style(
        {
            "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 8.0,
            "axes.labelsize": 9.2,
            "axes.titlesize": 10.25,
            "axes.linewidth": 0.65,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.fontsize": 7.65,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "path.simplify": False,
        }
    )


def draw_panel(axis, data, kind, method, title, label):
    times = data[f"{kind}_times_fs"]
    end = float(data[f"{kind}_end_fs"][0])
    limit = float(data["y_limit"][0])
    pairs = (f"MASH_{method}", "MASH_SBR", f"{method}_SBR")
    for pair, color in zip(pairs, ("#7B3294", "#D95F02", "#007C91")):
        axis.plot(
            times,
            data[f"{kind}_{pair}"],
            color=color,
            linewidth=1.12,
            solid_capstyle="round",
            marker="o" if len(times) == 1 else None,
            label=pair.replace("_", r" \& "),
        )

    # The radiation comparison starts at the first nonzero time.
    start = float(times[0]) if kind == "rad" and times[0] < end else 0.0
    axis.set_xlim(start, end)
    axis.set_ylim(0.0, limit)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axis.tick_params(length=3.0, width=0.6, pad=2.9)
    axis.tick_params(axis="y", pad=3.0)
    axis.set_xlabel(r"$t$ (fs)", labelpad=1.4)
    axis.set_ylabel(r"$C'(\widetilde{\rho}_A,\widetilde{\rho}_B)$", labelpad=1.4)
    axis.set_title(title, pad=4.2)
    axis.text(-0.148, 1.036, rf"\textbf{{{label}}}", transform=axis.transAxes, fontsize=9.8)
    axis.legend(
        loc="upper left" if kind == "fc" else "upper right",
        frameon=False,
        borderaxespad=0.32,
        labelspacing=0.19,
        handlelength=1.95,
        handletextpad=0.49,
    )


def render(data, output_dir):
    setup_style()
    # Page and panel geometry in PostScript points, with both time axes aligned.
    width, height = 246.0, 318.0
    figure = plt.figure(figsize=(width / 72.0, height / 72.0))
    for bottom, kind, method, title, label in (
        (184, "fc", "BR", "FC", "(a)"),
        (25, "rad", "PSBR", "Incoherent Radiation", "(b)"),
    ):
        axis = figure.add_axes([32 / width, bottom / height, 205 / width, 116 / height])
        draw_panel(axis, data, kind, method, title, label)

    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / "fig8.pdf")
    figure.savefig(output_dir / "fig8.png")
    plt.close(figure)


def main():
    root = Path(os.environ.get("MASH_BR_RUN_ROOT", Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("FIGURE_OUTPUT_DIR", root / "output/paper/figures")),
    )
    args = parser.parse_args()
    payload = args.payload or args.output_dir / "figure8_operator_discrepancy_data.npz"
    with np.load(payload, allow_pickle=False) as data:
        render(data, args.output_dir)
    print(args.output_dir / "fig8.pdf")


if __name__ == "__main__":
    main()
