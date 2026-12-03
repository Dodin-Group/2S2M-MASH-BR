#!/usr/bin/env python3
"""Render FC/radiation superfidelity-derived distances already computed in Julia."""

from __future__ import annotations

import argparse
from pathlib import Path
from display import latex_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PAIRS = (
    ("MASH_PSBR", r"MASH \& PSBR", "#7B3294", "-"),
    ("MASH_SBR", r"MASH \& SBR", "#D95F02", "-"),
    ("PSBR_SBR", r"PSBR \& SBR", "#007C91", "-"),
)
STEM = "fig8"


def setup_style() -> None:
    latex_style(
        {
            "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 10.0,
            "axes.labelsize": 10.83,
            "axes.titlesize": 12.63,
            "xtick.labelsize": 9.93,
            "ytick.labelsize": 9.93,
            "legend.fontsize": 8.12,
            "axes.linewidth": 0.9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def tick_spacing(end_time: float) -> float:
    target = end_time / 5.0
    scale = 10.0 ** np.floor(np.log10(target))
    choices = scale * np.asarray([1.0, 2.0, 2.5, 5.0, 10.0])
    return float(choices[np.argmin(np.abs(choices - target))])


def draw_panel(
    axis,
    times,
    curves,
    end_time,
    title,
    y_limit,
    start_time=0.0,
):
    for key, label, color, style in PAIRS:
        axis.plot(
            times,
            curves[key],
            color=color,
            linewidth=1.6,
            linestyle=style,
            marker="o" if len(times) == 1 else None,
            label=label,
        )
    axis.set_xlim(start_time if start_time < end_time else 0.0, end_time)
    axis.set_ylim(0.0, y_limit)
    spacing = tick_spacing(end_time)
    ticks = np.arange(0.0, end_time + 0.5 * spacing, spacing)
    axis.set_xticks(ticks[(ticks >= start_time) & (ticks <= end_time)])
    axis.set_yticks(np.linspace(0.0, y_limit / 1.02, 6))
    axis.set_xlabel(r"$t$ (fs)")
    axis.set_title(title, pad=5.0)


def render(
    output_dir,
    fc_times,
    fc_curves,
    radiation_times,
    radiation_curves,
    fc_end_time,
    radiation_end_time,
    y_limit,
):
    setup_style()
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(532.135 / 72.0, 217.887 / 72.0),
        sharey=True,
        constrained_layout=False,
        gridspec_kw={"wspace": 0.08},
    )
    draw_panel(axes[0], fc_times, fc_curves, fc_end_time, "FC", y_limit)
    draw_panel(
        axes[1],
        radiation_times,
        radiation_curves,
        radiation_end_time,
        "Incoherent Radiation",
        y_limit,
        start_time=float(radiation_times[0]),
    )

    axes[0].set_ylabel(r"$C'(\widetilde{\rho}_A,\widetilde{\rho}_B)$")
    axes[0].text(
        -0.125,
        1.04,
        "a)",
        transform=axes[0].transAxes,
        va="bottom",
        fontsize=12.89,
    )
    axes[1].text(
        -0.075,
        1.04,
        "b)",
        transform=axes[1].transAxes,
        va="bottom",
        fontsize=12.89,
    )
    for axis, quantum_method in zip(axes, ("BR", "PSBR")):
        handles, pair_labels = axis.get_legend_handles_labels()
        labels = [label.replace("PSBR", quantum_method) for label in pair_labels]
        axis.legend(
            handles=handles, labels=labels,
            loc="upper left" if axis is axes[0] else "upper right",
            bbox_to_anchor=(0.06 if axis is axes[0] else 0.94, 0.94),
            fontsize=8.12,
            frameon=True,
            fancybox=True,
            framealpha=1.0,
            facecolor="white",
            edgecolor="0.82",
            borderpad=0.45,
            labelspacing=0.25,
            handlelength=2.0,
            handletextpad=0.65,
            borderaxespad=0.0,
        )
        axis.get_legend().get_frame().set_linewidth(0.9)
    figure.subplots_adjust(left=0.10, right=0.985, bottom=0.18, top=0.86, wspace=0.08)
    figure.savefig(output_dir / f"{STEM}.pdf")
    figure.savefig(output_dir / f"{STEM}.png")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Draw Julia-prepared Figure 8 values")
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.payload, allow_pickle=False) as z:
        render(
            args.output_dir,
            z["fc_times_fs"],
            {p: z["fc_" + p] for p, *_ in PAIRS},
            z["rad_times_fs"],
            {p: z["rad_" + p] for p, *_ in PAIRS},
            float(z["fc_end_fs"][0]),
            float(z["rad_end_fs"][0]),
            float(z["y_limit"][0]),
        )
    print(args.output_dir / f"{STEM}.pdf")


if __name__ == "__main__":
    main()
