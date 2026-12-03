#!/usr/bin/env python3
"""Render Figures 3 and 6 from Julia-prepared coordinate densities and yields.

Each complete S1-over-S0 coordinate block has a 1.2:1 footprint. Figure 3
uses the Figure 2 sequential sheet colours, while Figure 6 retains the signed
radiative-response convention. The lower strip contains the method-resolved
conditioned quantum yield, already calculated from unfiltered data in Julia.
"""

from __future__ import annotations

from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from display import (
    PositivePowerNorm,
    SignedPowerNorm,
    SIGNED_CMAP,
    display_density,
    positive_state_cmap,
    latex_style,
    coordinate_limits,
    coordinate_extent,
)


TARGET_MANUSCRIPT_PPI = float(os.environ.get("MASH_BR_RASTER_PPI", "600"))
# Scale the standalone raster resolution for the figure's reduction to manuscript width.
FIGURE2_MANUSCRIPT_SCALE = 300.0 / 633.0
FIGURE4_MANUSCRIPT_SCALE = 300.0 / 636.0
FIGURE2_RASTER_DPI = TARGET_MANUSCRIPT_PPI * FIGURE2_MANUSCRIPT_SCALE
FIGURE4_RASTER_DPI = TARGET_MANUSCRIPT_PPI * FIGURE4_MANUSCRIPT_SCALE
METHODS = ("MASH", "PSBR", "SBR")
METHOD_STYLES = {
    "MASH": {"marker": "o", "linestyle": "-", "linewidth": 1.45},
    "PSBR": {"marker": "x", "linestyle": "--", "linewidth": 1.35},
    "SBR": {"marker": "s", "linestyle": ":", "linewidth": 1.65},
}
# Share the paper's fixed limits across like electronic sheets. Auto mode instead pools the selected
# methods and times.
FC_LIMITS = (1.5980565746552360e-2, 1.8350439435286137e-1)
RAD_LIMITS = (1.4105765867617269e-7, 4.008732990144023e-8)
STATE_LABEL_POSITION = (0.06, 0.88)
COLORBAR_CENTERS = {1: 0.86425, 0: 0.90925}
COLORBAR_WIDTH = 0.0075
COLORBAR_EXTENSION_FRACTION = 0.03
COLORBAR_OUTLINE_WIDTH = 0.95
COLORBAR_TICK_LENGTH = 3.0
COLORBAR_TICK_FONTSIZE = 17.0


def setup_style() -> None:
    latex_style(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath}",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "mathtext.fontset": "cm",
            "axes.linewidth": 0.95,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "font.size": 20.0,
            "axes.labelsize": 22.0,
            "axes.titlesize": 22.0,
            "xtick.labelsize": 17.0,
            "ytick.labelsize": 17.0,
            "legend.fontsize": 16.0,
            "savefig.dpi": 300,
        }
    )


def plot_yield_panel(
    axis, curves, snapshot_times_fs, snapshot_labels, end_time_fs, uncertainty=None, *, is_fc_panel
) -> None:
    nonzero_label_index = 0
    label_offset_scale = end_time_fs / (150.0 if is_fc_panel else 250.0)
    for snapshot_time, snapshot_label in zip(snapshot_times_fs, snapshot_labels):
        axis.axvline(
            snapshot_time,
            color="#B64949",
            linestyle=":",
            linewidth=1.0,
            zorder=1,
        )
        if snapshot_time > 1.0e-12:
            if is_fc_panel and nonzero_label_index < 2:
                # Place the early FC time labels inside their guide intervals on a common baseline.
                label_x = snapshot_time + label_offset_scale
                label_y = 0.91
                label_fontsize = 15.0
                horizontal_alignment = "left"
                vertical_alignment = "top"
            else:
                # Offset each time label from its guide, including the final FC snapshot.
                label_x = snapshot_time + 2.0 * label_offset_scale
                label_y = 0.055
                label_fontsize = 15.0
                horizontal_alignment = "left"
                vertical_alignment = "bottom"
            if snapshot_time > 0.82 * end_time_fs:
                label_x = snapshot_time - 0.01 * end_time_fs
                horizontal_alignment = "right"
                # Keep the endpoint labels clear of the yield legend.
                label_y = 0.91 - 0.18 * (nonzero_label_index % 2)
                vertical_alignment = "top"
            axis.text(
                label_x,
                label_y,
                rf"$\boldsymbol{{t={snapshot_label}\,\mathrm{{fs}}}}$",
                transform=axis.get_xaxis_transform(),
                rotation=0,
                ha=horizontal_alignment,
                va=vertical_alignment,
                color="0.20",
                fontsize=label_fontsize,
                fontweight="bold",
                zorder=2,
            )
            nonzero_label_index += 1
    for method in METHODS:
        time, values = curves[method]
        style = METHOD_STYLES[method]
        axis.plot(
            time,
            values,
            color="0.12",
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            marker=style["marker"],
            markevery=max(1, len(time) // 28),
            markersize=4.0,
            markerfacecolor="white" if method != "PSBR" else "none",
            markeredgewidth=0.9,
            label="BR" if is_fc_panel and method == "PSBR" else method,
            zorder=3,
        )
    axis.set_xlim(0.0, end_time_fs)
    axis.set_ylim(0.0, 1.0)
    if end_time_fs in (150.0, 250.0):
        axis.set_xticks(np.arange(0.0, end_time_fs + 0.1, 50.0))
    else:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    axis.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axis.set_xlabel(r"$t$ (fs)")
    axis.set_ylabel("")
    axis.grid(False)
    handles = [
        Line2D(
            [0],
            [0],
            color="0.12",
            marker=METHOD_STYLES[method]["marker"],
            linestyle=METHOD_STYLES[method]["linestyle"],
            linewidth=METHOD_STYLES[method]["linewidth"],
            markersize=5.0,
            markerfacecolor="white" if method != "PSBR" else "none",
            markeredgewidth=0.9,
            label="BR" if is_fc_panel and method == "PSBR" else method,
        )
        for method in METHODS
    ]
    axis.legend(
        handles=handles,
        loc="lower right",
        frameon=True,
        fancybox=False,
        edgecolor="0.25",
        fontsize=13.5,
        borderpad=0.27,
        labelspacing=0.22,
        handlelength=1.70,
        handletextpad=0.45,
        borderaxespad=0.48,
    )
    if uncertainty is not None:
        lower, upper = uncertainty
        axis.fill_between(
            curves["MASH"][0],
            lower,
            upper,
            color="0.3",
            alpha=0.15,
            linewidth=0,
            zorder=2,
        )


def plot_density_axis(
    axis,
    run,
    density,
    state: int,
    limit: float,
    signed: bool,
    show_x: bool,
    show_y: bool,
    show_state: bool,
) -> None:
    extent = coordinate_extent(run["x"], run["phi_deg"])
    panel = display_density(density, state, signed)
    cmap = SIGNED_CMAP if signed else positive_state_cmap(state)
    norm = SignedPowerNorm(limit) if signed else PositivePowerNorm(limit)
    axis.imshow(
        panel,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap=cmap,
        norm=norm,
        interpolation="bilinear",
        resample=True,
    )
    axis.set_xlim(run["phi_deg"][0], run["phi_deg"][-1])
    axis.set_ylim(run["x"][0], run["x"][-1])
    axis.set_xticks([-50, 50, 150, 250])
    axis.set_yticks([0, 6] if state == 1 else [-6, 0])
    if show_x:
        axis.set_xlabel(r"$\phi$ (deg)", labelpad=2.0)
    else:
        axis.tick_params(labelbottom=False)
    if not show_y:
        axis.tick_params(labelleft=False)
    if show_state:
        axis.text(
            *STATE_LABEL_POSITION,
            rf"$S_{state}$",
            ha="left",
            va="top",
            transform=axis.transAxes,
            fontsize=20.0,
            zorder=5,
        )


def add_colorbars(fig, axes, limits, signed: bool) -> None:
    heatmap_top = axes[(METHODS[0], 0, 1)].get_position().y1
    heatmap_bottom = axes[(METHODS[-1], 0, 0)].get_position().y0
    # Identify each electronic sheet under its own pointed colour bar.
    state_label_y = heatmap_bottom - 0.0175
    for state in (1, 0):
        x_position = COLORBAR_CENTERS[state] - 0.5 * COLORBAR_WIDTH
        color_axis = fig.add_axes(
            [x_position, heatmap_bottom, COLORBAR_WIDTH, heatmap_top - heatmap_bottom]
        )
        if signed:
            norm = SignedPowerNorm(limits[state])
            cmap = SIGNED_CMAP
            ticks = [
                -limits[state],
                -0.5 * limits[state],
                0.0,
                0.5 * limits[state],
                limits[state],
            ]
            exponent = int(np.floor(np.log10(limits[state])))
        else:
            norm = PositivePowerNorm(limits[state])
            cmap = positive_state_cmap(state)
            ticks = [0.0, 0.5 * limits[state], limits[state]]
            exponent = int(np.floor(np.log10(limits[state])))
        colorbar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=cmap),
            cax=color_axis,
            extend="both",
            extendfrac=COLORBAR_EXTENSION_FRACTION,
        )
        colorbar.set_ticks(ticks)
        colorbar.outline.set_edgecolor("black")
        colorbar.outline.set_linewidth(COLORBAR_OUTLINE_WIDTH)
        colorbar.ax.tick_params(
            direction="in",
            length=COLORBAR_TICK_LENGTH,
            width=COLORBAR_OUTLINE_WIDTH,
            labelsize=COLORBAR_TICK_FONTSIZE,
        )
        colorbar.ax.yaxis.set_ticks_position("right")
        scale = 10.0**exponent
        colorbar.ax.yaxis.set_major_formatter(
            FuncFormatter(
                lambda value, _position, scale=scale: (
                    "0" if abs(value) < 1.0e-18 else f"{value / scale:.1f}"
                )
            )
        )
        colorbar.ax.yaxis.get_offset_text().set_visible(False)
        # Centre the multiplication sign on the tip and set its power of ten to the right.
        tip_y = float(np.max(colorbar.outline.get_path().vertices[:, 1]))
        color_axis.annotate(
            r"$\times$",
            xy=(0.5, tip_y),
            xycoords="axes fraction",
            xytext=(0.0, 5.0),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=18.0,
            annotation_clip=False,
        )
        color_axis.annotate(
            rf"$10^{{{exponent}}}$",
            xy=(0.5, tip_y),
            xycoords="axes fraction",
            xytext=(5.5, 5.0),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=18.0,
            annotation_clip=False,
        )
        fig.text(
            color_axis.get_position().x0 + 0.5 * color_axis.get_position().width,
            state_label_y,
            rf"$S_{state}$",
            ha="center",
            va="center",
            fontsize=18.0,
        )


def render_figure(
    runs,
    limits,
    target_times,
    time_labels,
    yield_curves,
    yield_end_time_fs: float,
    signed: bool,
    png_path: Path,
    pdf_path: Path,
    raster_dpi: float,
    uncertainty=None,
) -> None:
    fig = plt.figure(figsize=(14.2, 11.8), dpi=180)
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=(3.0, 0.65),
        left=0.080,
        right=0.835,
        bottom=0.075,
        top=0.965,
        hspace=0.30,
    )
    method_grid = outer[0].subgridspec(3, 1, hspace=0.135)
    axes = {}

    for method_index, method in enumerate(METHODS):
        pair_grid = method_grid[method_index].subgridspec(
            2, 4, hspace=0.0, wspace=0.075
        )
        for time_index, _time_fs in enumerate(target_times):
            s1_axis = fig.add_subplot(pair_grid[0, time_index])
            s0_axis = fig.add_subplot(pair_grid[1, time_index], sharex=s1_axis)
            axes[(method, time_index, 1)] = s1_axis
            axes[(method, time_index, 0)] = s0_axis
            plot_density_axis(
                s1_axis,
                runs[method],
                runs[method]["rho"][time_index, 1],
                1,
                limits[1],
                signed,
                False,
                time_index == 0,
                time_index == 0,
            )
            plot_density_axis(
                s0_axis,
                runs[method],
                runs[method]["rho"][time_index, 0],
                0,
                limits[0],
                signed,
                method == METHODS[-1],
                time_index == 0,
                time_index == 0,
            )
            s1_axis.spines["bottom"].set_linewidth(0.80)
            s0_axis.spines["top"].set_linewidth(0.80)
            s1_axis.tick_params(bottom=False)
            if method == METHODS[0]:
                s1_axis.text(
                    0.5,
                    1.15,
                    rf"$t={time_labels[time_index]}\,\mathrm{{fs}}$",
                    transform=s1_axis.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=21.0,
                )

    # Each touching S1-over-S0 density pair has a 1.2:1 width-to-height ratio.
    fig.canvas.draw()
    target_pair_aspect = 1.2
    reference_axis = axes[(METHODS[0], 0, 1)]
    reference_width = reference_axis.get_position().width
    pair_height = (
        reference_width
        * fig.get_figwidth()
        / (target_pair_aspect * fig.get_figheight())
    )
    half_height = 0.5 * pair_height
    original_row_centres = []
    for method in METHODS:
        row_top = axes[(method, 0, 1)].get_position().y1
        row_bottom = axes[(method, 0, 0)].get_position().y0
        original_row_centres.append(0.5 * (row_top + row_bottom))

    first_pair_top = original_row_centres[0] + half_height
    inter_method_pair_gap = 0.13 * pair_height
    for method_index, method in enumerate(METHODS):
        row_centre = (
            first_pair_top
            - method_index * (pair_height + inter_method_pair_gap)
            - half_height
        )
        for time_index in range(len(target_times)):
            s1_axis = axes[(method, time_index, 1)]
            s0_axis = axes[(method, time_index, 0)]
            s1_position = s1_axis.get_position()
            s0_position = s0_axis.get_position()
            s1_axis.set_position(
                (s1_position.x0, row_centre, s1_position.width, half_height)
            )
            s0_axis.set_position(
                (
                    s0_position.x0,
                    row_centre - half_height,
                    s0_position.width,
                    half_height,
                )
            )

    yield_axis = fig.add_subplot(outer[1])
    plot_yield_panel(
        yield_axis,
        yield_curves,
        target_times,
        time_labels,
        yield_end_time_fs,
        uncertainty, is_fc_panel=not signed,
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inter_method_gaps = [
        axes[(METHODS[index], 0, 0)].get_position().y0
        - axes[(METHODS[index + 1], 0, 1)].get_position().y1
        for index in range(len(METHODS) - 1)
    ]
    reference_vertical_gap = float(np.mean(inter_method_gaps))
    coordinate_label_bottom = min(
        axes[(METHODS[-1], time_index, 0)]
        .xaxis.label.get_window_extent(renderer=renderer)
        .transformed(fig.transFigure.inverted())
        .y0
        for time_index in range(len(target_times))
    )
    panel_left = axes[(METHODS[0], 0, 1)].get_position().x0
    right_colourbar_edge = COLORBAR_CENTERS[0] + 0.5 * COLORBAR_WIDTH
    desired_yield_top = coordinate_label_bottom - 0.40 * reference_vertical_gap
    reference_yield_height = 0.74 * pair_height
    yield_axis.set_position(
        [
            panel_left,
            desired_yield_top - reference_yield_height,
            right_colourbar_edge - panel_left,
            reference_yield_height,
        ]
    )
    fig.canvas.draw()

    row_label_x = panel_left - 0.048
    coordinate_x_label_x = panel_left - 0.0135
    for method in METHODS:
        top = axes[(method, 0, 1)].get_position().y1
        bottom = axes[(method, 0, 0)].get_position().y0
        stack_center = 0.5 * (top + bottom)
        fc_br = not signed and method == "PSBR"
        # The manuscript sets the short FC label 0.7 pt below the stack centre.
        label_y = stack_center - 0.7 / (72 * fig.get_figheight()) if fc_br else stack_center
        fig.text(
            row_label_x,
            label_y,
            "BR" if fc_br else method,
            rotation=90,
            ha="center",
            va="center",
            fontsize=25.5,
        )
        fig.text(
            coordinate_x_label_x,
            stack_center,
            r"$x$",
            rotation=90,
            ha="center",
            va="center",
            fontsize=22.0,
        )
    yield_position = yield_axis.get_position()
    fig.text(
        row_label_x,
        yield_position.y0 + 0.5 * yield_position.height,
        "Quantum Yield",
        rotation=90,
        ha="center",
        va="center",
        fontsize=18.0,
    )

    add_colorbars(fig, axes, limits, signed)

    fig.savefig(png_path, dpi=raster_dpi, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, dpi=raster_dpi, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main(kind):
    """Draw Figure 3 (fc) or 6 (rad) from its Julia-prepared payload."""
    base = Path(__file__).resolve().parents[1]
    output = Path(os.environ.get("FIGURE_OUTPUT_DIR", base / "output/paper/figures"))
    fc = kind == "fc"
    stem = output / ("figure3_fc_dynamics" if fc else "figure6_radiation")
    older = output / ("Figure2_FC_dynamics.npz" if fc else "Figure4_radiation.npz")
    payload = stem.with_suffix(".npz")
    if not payload.is_file() and older.is_file():
        payload = older
    with np.load(payload, allow_pickle=False) as z:
        runs = {
            m: dict(rho=z[m.lower() + "_density"], x=z["x"], phi_deg=z["phi_deg"])
            for m in ("MASH", "PSBR", "SBR")
        }
        curves = {
            m: (z[m.lower() + "_times_fs"], z[m.lower() + "_yield"]) for m in runs
        }
        snapshots = z["snapshots_fs"]
        lower, upper = z["mash_yield_lower"], z["mash_yield_upper"]
        end_time = float(z["end_time_fs"][0])
    stem = output / ("fig3" if fc else "fig6")
    setup_style()
    limits = coordinate_limits(runs, FC_LIMITS if fc else RAD_LIMITS, not fc)
    render_figure(
        runs,
        limits,
        snapshots,
        tuple(f"{t:g}" for t in snapshots),
        curves,
        end_time,
        not fc,
        stem.with_suffix(".png"),
        stem.with_suffix(".pdf"),
        FIGURE2_RASTER_DPI if fc else FIGURE4_RASTER_DPI,
        uncertainty=(lower, upper) if fc else None,
    )
    print(stem.with_suffix(".pdf"))
