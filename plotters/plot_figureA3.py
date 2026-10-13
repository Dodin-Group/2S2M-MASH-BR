"""Figure A3 layout with the same coordinate readout as Figures 2 and 4."""

from pathlib import Path
import argparse

from dynamics import METHODS, plot_density_axis, setup_style
from display import (
    PositivePowerNorm,
    SignedPowerNorm,
    SIGNED_CMAP,
    positive_state_cmap,
    coordinate_limits,
)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FuncFormatter

# Uses separately calculated 3 ps endpoints, in MASH/PSBR/SBR order:
# python3 plotters/plot_figureA3.py --fc fc_mash.npz fc_psbr.npz fc_sbr.npz \
#     --rad rad_mash.npz rad_psbr.npz rad_sbr.npz
# Only endpoint arrays remain in memory between input loads.

# Frozen publication-renderer limits, shared across methods in (S0, S1) order.
# Set MASH_BR_PLOT_SCALES=auto to pool the displayed endpoint maxima instead.
FC_LIMITS = (0.03731006563185841, 0.12728733050227065)
RADIATION_LIMITS = (5.97218540406075e-6, 1.7959692888629726e-7)


def add_colourbars(fig, row_bottom, row_top, limits, signed, show_labels):
    for state, x_position in ((1, 0.858), (0, 0.918)):
        axis = fig.add_axes([x_position, row_bottom, 0.0125, row_top - row_bottom])
        norm = (
            SignedPowerNorm(limits[state])
            if signed
            else PositivePowerNorm(limits[state])
        )
        cmap = SIGNED_CMAP if signed else positive_state_cmap(state)
        ticks = (
            [
                -limits[state],
                -0.5 * limits[state],
                0.0,
                0.5 * limits[state],
                limits[state],
            ]
            if signed
            else [0.0, 0.5 * limits[state], limits[state]]
        )
        colourbar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=cmap), cax=axis, extend="both"
        )
        colourbar.set_ticks(ticks)
        exponent = int(np.floor(np.log10(limits[state])))
        scale = 10.0**exponent
        colourbar.ax.yaxis.set_major_formatter(
            FuncFormatter(
                lambda value, _position, scale=scale: (
                    "0" if abs(value) < 1.0e-18 else f"{value / scale:.1f}"
                )
            )
        )
        colourbar.ax.tick_params(labelsize=16.0, pad=3.0)
        colourbar.ax.yaxis.get_offset_text().set_visible(False)
        tip_y = float(np.max(colourbar.outline.get_path().vertices[:, 1]))
        axis.annotate(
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
        axis.annotate(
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
        if show_labels:
            position = axis.get_position()
            fig.text(
                position.x0 + 0.5 * position.width,
                row_bottom - 0.031,
                rf"$S_{state}$",
                ha="center",
                va="top",
                fontsize=18.0,
            )


def render(fc, radiation, destination: Path):
    setup_style()
    width, height = 14.2, 8.25
    figure = plt.figure(figsize=(width, height), dpi=180)
    left, right, bottom = 0.100, 0.835, 0.105
    method_gap, row_gap, aspect = 0.030, 0.046, 1.2
    pair_width = (right - left - 2.0 * method_gap) / 3.0
    pair_height = pair_width * width / (aspect * height)
    half_height = 0.5 * pair_height
    upper_bottom = bottom + pair_height + row_gap
    rows = (
        ("FC", fc, FC_LIMITS, False, upper_bottom),
        ("Incoherent Radiation", radiation, RADIATION_LIMITS, True, bottom),
    )
    for title, runs, limits, signed, row_bottom in rows:
        limits = coordinate_limits(runs, limits, signed)
        for index, method in enumerate(METHODS):
            panel_left = left + index * (pair_width + method_gap)
            s1 = figure.add_axes(
                [panel_left, row_bottom + half_height, pair_width, half_height]
            )
            s0 = figure.add_axes([panel_left, row_bottom, pair_width, half_height])
            for state, axis in ((1, s1), (0, s0)):
                plot_density_axis(
                    axis,
                    runs[method],
                    runs[method]["rho"][state],
                    state,
                    limits[state],
                    signed,
                    signed and state == 0,
                    index == 0,
                    index == 0,
                )
                axis.set_xlim(-90.0, 270.0)
                axis.set_ylim(-7.0, 7.0)
            s1.spines["bottom"].set_linewidth(0.80)
            s0.spines["top"].set_linewidth(0.80)
            s1.tick_params(bottom=False)
            if not signed:
                s1.set_title(method, fontsize=23.0, pad=11.0)
        center = row_bottom + 0.5 * pair_height
        figure.text(
            left - 0.041,
            center,
            title,
            rotation=90,
            ha="center",
            va="center",
            fontsize=22.0,
        )
        figure.text(
            left - 0.018,
            center,
            r"$x$",
            rotation=90,
            ha="center",
            va="center",
            fontsize=22.0,
        )
        add_colourbars(
            figure, row_bottom, row_bottom + pair_height, limits, signed, signed
        )

    destination.mkdir(parents=True, exist_ok=True)
    stem = destination / "figA3_long_time_3ps"
    figure.savefig(
        stem.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0.035
    )
    figure.savefig(
        stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.035
    )
    plt.close(figure)
    return stem.with_suffix(".pdf")


def load_final(path, key):
    with np.load(path, allow_pickle=False) as source:
        if "times_fs" not in source or float(source["times_fs"][-1]) != 3000.0:
            raise ValueError(f"{path} is not a 3000 fs endpoint")
        return dict(
            x=source["x_grid"],
            phi_deg=np.rad2deg(source["phi_grid"]),
            # Copy the endpoint so the full movie array can be released.
            rho=source[key][..., -1].copy(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fc", type=Path, nargs=3, required=True, metavar=("MASH", "PSBR", "SBR")
    )
    parser.add_argument(
        "--rad", type=Path, nargs=3, required=True, metavar=("MASH", "PSBR", "SBR")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "output/paper/figures",
    )
    args = parser.parse_args()
    fc = {method: load_final(path, "rho_2d") for method, path in zip(METHODS, args.fc)}
    radiation = {
        method: load_final(path, "rho_2d_radiative_response")
        for method, path in zip(METHODS, args.rad)
    }
    print(render(fc, radiation, args.output_dir))


if __name__ == "__main__":
    main()
