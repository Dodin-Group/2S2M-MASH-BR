#!/usr/bin/env python3
"""Render the linearised operator-action comparison prepared in Julia.

Both rows represent the same five operators, including the reference states.
The 1 fs factor scales increments and is not a propagated snapshot time.
"""

from pathlib import Path
import os
from display import coordinate_extent, latex_style

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import (
    ListedColormap,
    LogNorm,
    Normalize,
)
from matplotlib.ticker import FuncFormatter


HERE = Path(__file__).resolve().parent
TARGET_MANUSCRIPT_PPI = float(os.environ.get("MASH_BR_RASTER_PPI", "600"))
# Figure 3 is reduced to 63.1912% of its standalone PDF size in the manuscript.
FIGURE3_MANUSCRIPT_SCALE = 400.0 / 633.0
FIGURE3_RASTER_DPI = TARGET_MANUSCRIPT_PPI * FIGURE3_MANUSCRIPT_SCALE
FIGURE3_FONT_SCALE = 1.15
STATE_LABEL_POSITION = (0.06, 0.88)


def main():
    OUTDIR = Path(
        os.environ.get("FIGURE_OUTPUT_DIR", HERE.parent / "output/paper/figures")
    )
    OUTDIR.mkdir(parents=True, exist_ok=True)
    DATA = Path(os.environ.get("FIG3_PLOT_PAYLOAD", OUTDIR / "figure3_plot_data.npz"))
    with np.load(DATA, allow_pickle=False) as payload:
        matrices = payload["matrices"]
        coordinate_display = payload["coordinate_display"]
        x, phi_deg = payload["x"], payload["phi_deg"]
        nstates = int(payload["nstates"][0])
    panel_density_limits = np.ones((5, 2))

    titles = (
        r"$\left|\rho_{\mathrm{FC}}\right|$",
        r"$\left|\rho_{\mathrm{Radiative}}\;(\mathrm{MASH})\right|$",
        r"$\left|\rho_{\mathrm{Radiative}}\;(\mathrm{PSBR})\right|$",
        r"$\left|\rho_{\mathrm{Radiative}}\;(\mathrm{SBR})\right|$",
        (
            r"$\left|\tilde{\rho}_{\mathrm{FC}}^{\mathrm{prep}}"
            r"-\tilde{\rho}_{\mathrm{Radiative}}^{\mathrm{prep}}\right|$"
        ),
    )

    matrix_min = 1.0e-16
    matrix_max = 1.0

    # Julia supplies max-pooled matrix moduli with column-amplitude scaling already
    # applied: FC by its maximum after the action, radiation by dt*max(r_i),
    # preparation difference by 1.
    # A shared LogNorm follows. The common radiative ground entry saturates.
    # Lower inputs are moduli of coordinate diagonals, each sheet divided by its
    # own maximum after transformation/subtraction. They compare shape, not weight.
    # Match the shared warm-white coordinate background used by Figures 1--4.
    FIGURE_PANEL_WHITE = np.asarray((253.0 / 255.0, 251.0 / 255.0, 243.0 / 255.0, 1.0))
    FIGURE1_S0_ZERO = FIGURE_PANEL_WHITE
    FIGURE1_S0_MAX = np.asarray((0.780, 0.050, 0.050, 1.0))
    FIGURE1_S1_ZERO = FIGURE_PANEL_WHITE
    FIGURE1_S1_MAX = np.asarray((0.150, 0.250, 0.900, 1.0))

    latex_style(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 14 * FIGURE3_FONT_SCALE,
            "axes.titlesize": 15.5 * FIGURE3_FONT_SCALE,
            "axes.labelsize": 14 * FIGURE3_FONT_SCALE,
            "xtick.labelsize": 13 * FIGURE3_FONT_SCALE,
            "ytick.labelsize": 13 * FIGURE3_FONT_SCALE,
            "figure.dpi": 160,
            "savefig.dpi": FIGURE3_RASTER_DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    matrix_cmap = plt.get_cmap("plasma").copy()
    matrix_cmap.set_bad("#fdfdfd")

    # The SBR radiative control is diagonal by construction.  White therefore has
    # a precise meaning in that panel: an exactly zero matrix element.  The other
    # four matrices are dense, so their low end is clipped to the darkest
    # colour instead of being mistaken for missing data.
    secular_matrix_columns = {3}

    def sequential_state_cmap(state):
        pale_zero, positive_max = (
            (FIGURE1_S0_ZERO, FIGURE1_S0_MAX)
            if state == 0
            else (FIGURE1_S1_ZERO, FIGURE1_S1_MAX)
        )
        colours = np.linspace(pale_zero, positive_max, 512)
        name = (
            "sequential_s0_white_to_red"
            if state == 0
            else "sequential_s1_white_to_blue"
        )
        return ListedColormap(colours, name=name)

    fig = plt.figure(figsize=(11.4, 4.85), constrained_layout=False)
    outer = fig.add_gridspec(
        2,
        7,
        width_ratios=(0.060, 0.270, 1, 1, 1, 1, 1),
        height_ratios=(1.0, 0.832),
        left=0.065,
        right=0.985,
        bottom=0.095,
        top=0.955,
        wspace=0.14,
        hspace=0.0,
    )
    panel_columns = (2, 3, 4, 5, 6)
    matrix_axes = [fig.add_subplot(outer[0, column]) for column in panel_columns]
    left_magnitude_axis = fig.add_subplot(outer[0, 0])

    def coordinate_axes_for_row(row):
        axes = []
        for column in panel_columns:
            subgrid = outer[row, column].subgridspec(2, 1, hspace=0.0)
            axes.append(
                (fig.add_subplot(subgrid[0, 0]), fig.add_subplot(subgrid[1, 0]))
            )
        return axes

    sector_axes = coordinate_axes_for_row(1)
    left_sector_cbars = outer[1, 0].subgridspec(2, 1, hspace=0.75)
    left_s1_axis = fig.add_subplot(left_sector_cbars[0, 0])
    left_s0_axis = fig.add_subplot(left_sector_cbars[1, 0])
    coordinate_x_label = fig.text(
        0.0,
        0.0,
        r"$x$",
        rotation=90,
        ha="center",
        va="center",
    )

    for column, (axis, title, matrix) in enumerate(zip(matrix_axes, titles, matrices)):
        clipped_matrix = np.clip(matrix, matrix_min, matrix_max)
        displayed_matrix = (
            np.ma.masked_where(matrix == 0.0, clipped_matrix)
            if column in secular_matrix_columns
            else clipped_matrix
        )
        matrix_norm = LogNorm(vmin=matrix_min, vmax=matrix_max)
        displayed_cmap = matrix_cmap
        axis.imshow(
            displayed_matrix,
            origin="lower",
            extent=(0.5, nstates + 0.5, 0.5, nstates + 0.5),
            cmap=displayed_cmap,
            norm=matrix_norm,
            interpolation="nearest",
            rasterized=True,
        )
        axis.set_title(
            title,
            fontsize=(13.5 if column == 4 else 14.0) * FIGURE3_FONT_SCALE,
            pad=8.0,
        )
        axis.set_box_aspect(1)
        axis.set_xlabel(r"$j$")
        axis.set_ylabel(r"$i$" if column == 0 else "")
        axis.set_xticks(())
        axis.set_yticks(())

    matrix_colorbars = (
        (
            fig.colorbar(
                mpl.cm.ScalarMappable(
                    norm=LogNorm(vmin=matrix_min, vmax=matrix_max),
                    cmap=matrix_cmap,
                ),
                cax=left_magnitude_axis,
            ),
            "",
        ),
    )
    for colorbar, label in matrix_colorbars:
        colorbar.set_ticks((1.0e-16, 1.0e-12, 1.0e-8, 1.0e-4, 1.0e-1))
        colorbar.ax.tick_params(labelsize=11.25 * FIGURE3_FONT_SCALE)
        colorbar.set_label(label, fontsize=11.0 * FIGURE3_FONT_SCALE)
    matrix_colorbars[0][0].ax.yaxis.set_ticks_position("left")
    matrix_colorbars[0][0].ax.yaxis.set_label_position("left")

    extent = coordinate_extent(x, phi_deg)

    def format_coordinate_pair(column, axis_s1, axis_s0, *, show_xlabel):
        axis_s1.tick_params(labelbottom=False)
        axis_s0.set_xlabel(r"$\phi$ (deg)" if show_xlabel else "")
        for axis in (axis_s1, axis_s0):
            axis.set_xticks((-50, 50, 150, 250))
            axis.tick_params(
                axis="y",
                left=False,
                labelleft=False,
                right=False,
                labelright=False,
            )

        if column == 0:
            axis_s1.set_yticks((0, 6))
            axis_s0.set_yticks((-6, 0))
            for axis in (axis_s1, axis_s0):
                axis.yaxis.set_ticks_position("left")
                axis.tick_params(
                    axis="y",
                    left=True,
                    labelleft=True,
                    right=False,
                    labelright=False,
                    labelsize=13 * FIGURE3_FONT_SCALE,
                    pad=4.0,
                )
        else:
            axis_s1.set_yticks(())
            axis_s0.set_yticks(())
        if column == 0:
            axis_s1.text(
                *STATE_LABEL_POSITION,
                r"$S_1$",
                transform=axis_s1.transAxes,
                ha="left",
                va="top",
            )
            axis_s0.text(
                *STATE_LABEL_POSITION,
                r"$S_0$",
                transform=axis_s0.transAxes,
                ha="left",
                va="top",
            )

    for column, (axis_s1, axis_s0) in enumerate(sector_axes):
        for state, axis in ((1, axis_s1), (0, axis_s0)):
            limit = panel_density_limits[column, state]
            panel_cmap = sequential_state_cmap(state)
            panel_norm = Normalize(vmin=0.0, vmax=limit, clip=True)
            axis.imshow(
                coordinate_display[column, state],
                origin="lower",
                extent=extent,
                aspect="auto",
                cmap=panel_cmap,
                norm=panel_norm,
                interpolation="bilinear",
                rasterized=True,
            )
            axis.set_xlim(phi_deg[0], phi_deg[-1])
            axis.set_ylim(x[0], x[-1])
        format_coordinate_pair(column, axis_s1, axis_s0, show_xlabel=True)

    left_sector_mappables = {
        state: mpl.cm.ScalarMappable(
            norm=Normalize(vmin=0.0, vmax=1.0, clip=True),
            cmap=sequential_state_cmap(state),
        )
        for state in (0, 1)
    }
    sector_colorbars = (
        (
            fig.colorbar(left_sector_mappables[1], cax=left_s1_axis),
            r"$S_1$",
            1.0,
        ),
        (
            fig.colorbar(left_sector_mappables[0], cax=left_s0_axis),
            r"$S_0$",
            1.0,
        ),
    )
    for colorbar, label, limit in sector_colorbars:
        colorbar.set_ticks((0.0, 0.5 * limit, limit))
        colorbar.ax.tick_params(labelsize=11.25 * FIGURE3_FONT_SCALE)
        colorbar.ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:g}")
        )
        colorbar.ax.yaxis.get_offset_text().set_visible(False)
    for colorbar, _, _ in sector_colorbars:
        colorbar.ax.yaxis.set_ticks_position("left")
        colorbar.ax.yaxis.set_label_position("left")
    fig.canvas.draw()
    matrix_position = matrix_axes[0].get_position()

    # Give each complete stacked S1/S0 pair a 1.2:1 width-to-height
    # footprint. Each sheet has half that height.
    coordinate_pair_aspect = 1.2
    matrix_to_coordinate_gap_inches = 0.31
    coordinate_pair_top = (
        matrix_position.y0 - matrix_to_coordinate_gap_inches / fig.get_figheight()
    )
    for axis_s1, axis_s0 in sector_axes:
        position_s1 = axis_s1.get_position()
        position_s0 = axis_s0.get_position()
        half_height = 0.5 * matrix_position.height / coordinate_pair_aspect
        split_y = coordinate_pair_top - half_height
        axis_s1.set_position((position_s1.x0, split_y, position_s1.width, half_height))
        axis_s0.set_position(
            (position_s0.x0, split_y - half_height, position_s0.width, half_height)
        )

    # Use one coordinate label for the complete stacked pair.  Its horizontal
    # position is fixed below after the common label gutter has been measured.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    i_label_bounds = matrix_axes[0].yaxis.label.get_window_extent(renderer)
    coordinate_pair_center = 0.5 * (
        sector_axes[0][0].get_position().y1 + sector_axes[0][1].get_position().y0
    )

    # Leave room between the compact state colour bars for their labels while
    # anchoring the outer edges to the complete coordinate stack.
    s1_panel_position = sector_axes[0][0].get_position()
    s0_panel_position = sector_axes[0][1].get_position()
    s1_colorbar_position = left_s1_axis.get_position()
    s0_colorbar_position = left_s0_axis.get_position()
    state_colorbar_height = 0.76 * s1_panel_position.height
    left_s1_axis.set_position(
        (
            s1_colorbar_position.x0,
            s1_panel_position.y1 - state_colorbar_height,
            s1_colorbar_position.width,
            state_colorbar_height,
        )
    )
    left_s0_axis.set_position(
        (
            s0_colorbar_position.x0,
            s0_panel_position.y0,
            s0_colorbar_position.width,
            state_colorbar_height,
        )
    )
    for colorbar_axis in (left_magnitude_axis,):
        position = colorbar_axis.get_position()
        colorbar_axis.set_position(
            (position.x0, matrix_position.y0, position.width, matrix_position.height)
        )

    # Align all three colour bars to one x position and width, with a 0.164-inch
    # outer gap at the rendered figure size.
    reference_colorbar_position = left_magnitude_axis.get_position()
    i_label_left_figure = fig.transFigure.inverted().transform(
        (i_label_bounds.x0, 0.0)
    )[0]
    target_colorbar_gap = 0.164 / fig.get_figwidth()
    aligned_colorbar_right = i_label_left_figure - target_colorbar_gap
    aligned_colorbar_x = aligned_colorbar_right - reference_colorbar_position.width
    for colorbar_axis in (left_magnitude_axis, left_s1_axis, left_s0_axis):
        position = colorbar_axis.get_position()
        colorbar_axis.set_position(
            (
                aligned_colorbar_x,
                position.y0,
                reference_colorbar_position.width,
                position.height,
            )
        )

    # Label each state explicitly below its own colour bar. Figure-level text keeps
    # the placement stable after the manually aligned axes are tightly cropped.
    state_colorbar_label_gap = 0.045 / fig.get_figheight()
    for colorbar_axis, label in ((left_s1_axis, r"$S_1$"), (left_s0_axis, r"$S_0$")):
        position = colorbar_axis.get_position()
        fig.text(
            0.5 * (position.x0 + position.x1),
            position.y0 - state_colorbar_label_gap,
            label,
            ha="center",
            va="top",
            fontsize=mpl.rcParams["axes.labelsize"],
        )
    # Centre i and x in the actual horizontal whitespace between the aligned
    # colour bars and the first panel, exactly as j is centred in the vertical
    # whitespace between the matrix and coordinate panels.
    label_gutter_left = left_magnitude_axis.get_position().x1
    label_gutter_right = matrix_axes[0].get_position().x0
    shared_axis_label_x = 0.5 * (label_gutter_left + label_gutter_right)
    coordinate_x_label.set_position((shared_axis_label_x, coordinate_pair_center))

    # Replace the automatically positioned axis labels with figure-coordinate
    # text.  This keeps the small rightward i/x nudge and the inter-panel j
    # centring invariant between the screen render and publication PDF.
    matrix_axes[0].set_ylabel("")
    matrix_i_target = (
        shared_axis_label_x,
        0.5 * (matrix_position.y0 + matrix_position.y1),
    )
    matrix_i_label = fig.text(
        *matrix_i_target,
        r"$i$",
        rotation=90,
        ha="center",
        va="center",
        fontsize=mpl.rcParams["axes.labelsize"],
    )

    matrix_j_labels = []
    matrix_j_targets = []
    for matrix_axis, (axis_s1, _) in zip(matrix_axes, sector_axes):
        matrix_axis.set_xlabel("")
        matrix_axis_position = matrix_axis.get_position()
        s1_axis_position = axis_s1.get_position()
        target = (
            0.5 * (matrix_axis_position.x0 + matrix_axis_position.x1),
            0.5 * (matrix_axis_position.y0 + s1_axis_position.y1),
        )
        matrix_j_targets.append(target)
        matrix_j_labels.append(
            fig.text(
                *target,
                r"$j$",
                ha="center",
                va="center",
                fontsize=mpl.rcParams["axes.labelsize"],
            )
        )

    def center_text_bbox(artist, target):
        """Place the rendered glyph centre at a figure-coordinate target."""
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = artist.get_window_extent(renderer)
        current = fig.transFigure.inverted().transform(
            (0.5 * (bounds.x0 + bounds.x1), 0.5 * (bounds.y0 + bounds.y1))
        )
        position = np.asarray(artist.get_position(), dtype=float)
        artist.set_position(position + np.asarray(target) - current)

    center_text_bbox(matrix_i_label, matrix_i_target)
    center_text_bbox(coordinate_x_label, (shared_axis_label_x, coordinate_pair_center))
    for artist, target in zip(matrix_j_labels, matrix_j_targets):
        center_text_bbox(artist, target)

    stem = OUTDIR / "figure3_operator_validation_matrix_and_coordinate"
    fig.savefig(
        stem.with_suffix(".png"),
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white",
    )
    fig.savefig(
        stem.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white",
    )
    plt.close(fig)
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
