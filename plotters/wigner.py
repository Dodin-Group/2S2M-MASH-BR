"""Render Wigner Figures 4, 5, 7 and S5–S7 from the saved native-grid distributions."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap

from display import DISPLAY_GAMMA, NEUTRAL, SignedPowerNorm, coordinate_extent
from dynamics import plt, setup_style
from torsion import BAR_WIDTH, draw_illuminated_torsion


# Each page has one signed colour scale shared by all methods and times.
LIMITS = {"4": 0.03, "5": 0.05, "7": 4e-8, "s5": 0.25, "s6": 0.25, "s7": 3e-9}
PDF_TITLES = {
    "7": "Full illuminated state at x = 0 with direct MASH bins, including the ground contribution",
    "s5": "S5 Franck-Condon relaxation, full state at cis, directly binned MASH, exponent 0.35",
    "s6": "S6 Incoherent excitation, full illuminated state, directly binned MASH, exponent 0.35",
    "s7": "S7 Incoherent excitation, full illuminated state, directly binned MASH, exponent 0.35",
}
WIDTH = 150 * 72 / 25.4  # 150 mm in PostScript points
NATIVE_WIDTH = 954.6897565998  # Native width of the typeset coordinate panels
SCALE = WIDTH / NATIVE_WIDTH


def palette(torsion):
    """Anchor the signed palettes at the same cream (#FEFCF7) for zero weight."""
    colors = np.loadtxt(Path(__file__).with_name("wigner_palette.csv"), delimiter=",")
    mid = len(colors) // 2
    cream = np.rint(255 * np.asarray(NEUTRAL))
    if torsion:
        colors[mid - 24:mid + 1] = np.linspace(colors[mid - 24], cream, 25)
        colors[mid:mid + 25] = np.linspace(cream, colors[mid + 24], 25)
    else:
        distance = np.abs(np.arange(len(colors)) - mid) / (mid / 8)
        taper = (1 + np.cos(np.pi * np.minimum(distance, 1))) / 2
        colors = np.clip(colors + taper[:, None] * (cream - colors[mid]), 0, 255)
    return LinearSegmentedColormap.from_list("wigner", colors / 255, N=4097)


def bin_limits(edges):
    """An image extent is exact only for uniform, increasing bin edges."""
    if (edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all()
            or edges[-1] <= edges[0]
            or not np.allclose(np.diff(edges), edges[1] - edges[0], rtol=1e-10, atol=1e-12)):
        raise ValueError("Direct MASH bins need uniformly increasing edges")
    return edges[0], edges[-1]


class Panels:
    """Match each (vertical, horizontal, time) array to its own physical grid."""

    def __init__(self, figure, data):
        self.supplement = figure.startswith("s")
        self.times = data["times_fs"]
        count = 5 if self.supplement else 4
        if (self.times.shape != (count,) or not np.isfinite(self.times).all()
                or not np.all(np.diff(self.times) > 0)):
            raise ValueError(f"Expected {count} increasing snapshot times for {figure}")
        self.names = ("MASH", "BR" if figure in ("4", "5", "s5") else "PSBR", "SBR")
        self.fields = [data[method.lower()] for method in self.names]
        self.torsion = figure in ("5", "7")
        self.cmap = palette(self.torsion)
        self.norm = SignedPowerNorm(LIMITS[figure], gamma=DISPLAY_GAMMA if self.torsion else 0.35)

        if self.torsion:
            p, angles, bins = data["p_phi"], data["phi_deg"], data["mash_phi_deg"]
            mash_extent, quantum_extent = coordinate_extent(p, bins), coordinate_extent(p, angles)
            mash_shape, quantum_shape = (p.size, bins.size), (p.size, angles.size)
            self.axes = dict(xlim=(-90, 270), ylim=(-105, 105),
                             xticks=[-50, 50, 150, 250], yticks=[-90, 0, 90])
            self.xlabel, self.ylabel = r"$\phi\ (\mathrm{deg})$", r"$p_\phi$"
        else:
            x, p = data["x"], data["px"]
            xe, pe = data["mash_x_edges"], data["mash_px_edges"]
            mash_extent, quantum_extent = (*bin_limits(pe), *bin_limits(xe)), coordinate_extent(x, p)
            mash_shape, quantum_shape = (xe.size - 1, pe.size - 1), (x.size, p.size)
            self.axes = dict(xlim=(p[0], p[-1]), ylim=(x[0], x[-1]),
                             xticks=[-5, 0, 5], yticks=[-5, 0, 5])
            self.xlabel, self.ylabel = r"$p_x$", r"$x$"
        self.extents = (mash_extent, quantum_extent, quantum_extent)
        for name, field in zip(self.names, self.fields):
            shape = (mash_shape if name == "MASH" else quantum_shape) + (count,)
            if field.shape != shape or not np.isfinite(field).all():
                raise ValueError(f"Expected a finite {name} Wigner array of shape {shape}")

    def draw(self, ax, row, col, *, rasterized=False):
        # Display every bin directly, without filtering or regridding to the quantum mesh.
        ax.imshow(self.fields[row][:, :, col], origin="lower", extent=self.extents[row],
                  aspect="auto", cmap=self.cmap, norm=self.norm, interpolation="nearest",
                  resample=False, rasterized=rasterized)
        ax.set(**self.axes)
        ax.tick_params(labelbottom=row == 2, labelleft=col == 0)
        if col == 0:
            # Leave space at the zero tick for the vertical axis label.
            ax.yaxis.get_major_ticks()[1].label1.set_visible(False)

    def colorbar(self, fig, ax, extendfrac):
        limit = self.norm.vmax
        exponent = int(np.floor(np.log10(limit)))
        step = limit / 10.0**exponent
        bar = fig.colorbar(ScalarMappable(norm=self.norm, cmap=self.cmap), cax=ax,
                           ticks=[-limit, 0, limit], extend="both", extendfrac=extendfrac)
        bar.set_ticklabels(["$-%g$" % step, "$0$", "$%g$" % step])
        bar.minorticks_off()
        return bar, rf"$\times 10^{{{exponent}}}$"


def draw_grid(panels, folder):
    """Franck–Condon pages and the five-column supplementary tuning-mode pages."""
    si = panels.supplement
    if si:
        # Add one column at the four-column panel pitch before reducing to 150 mm.
        left, right, bottom, top = 25.25, 28.65, 23., 13.
        pitch = (WIDTH - left - right + 3.) / 4
        width = WIDTH + pitch
        side = (width - left - right) / (5 + 4 * .075)
        gap, row_gap, height = .075 * side, .13 * .535 * side, side
        dpi = 450 * SCALE * (pitch - 3.) / side
        method_x, axis_x = 6.95, left - .0135 * 14.2 * 72 * SCALE
        title_pad, xlabel_y = 3., 4.8
        tick_length, tick_width, tick_pad = 2., .5, 1.15
        bar_length, bar_width, bar_pad = 1.65, .45, 1.25
    else:
        left, right, bottom, top = 30.3, 30.3, 23.2, 14.4
        width = WIDTH
        gap = row_gap = 6.15
        side = (width - left - right - 3 * gap) / 4
        height = .535 * side if panels.torsion else side
        dpi = 650 * SCALE
        method_x, axis_x = 6.1, left - 6.6
        title_pad, xlabel_y = 3.65, 4.2
        tick_length, tick_width, tick_pad = 1.75, .45, 1.25
        bar_length, bar_width, bar_pad = 1.55, .43, 1.4

    body = 3 * height + 2 * row_gap
    page_height = bottom + body + top
    plt.rcParams["axes.linewidth"] = (.55 if si else .52) / SCALE
    fig = plt.figure(figsize=(width / (72 * SCALE), page_height / (72 * SCALE)))

    def label(x, y, text, size, rotation=0, va="center"):
        fig.text(x / width, y / page_height, text, fontsize=size / SCALE,
                 rotation=rotation, ha="center", va=va)

    def axes(x, y, w, h):
        return fig.add_axes((x / width, y / page_height, w / width, h / page_height))

    for col, time in enumerate(panels.times):
        x = left + col * (side + gap)
        label(x + side / 2, bottom + body + title_pad, rf"$t={time:g}\,\mathrm{{fs}}$",
              9.5, va="baseline")
        label(x + side / 2, xlabel_y, panels.xlabel, 10.5, va="baseline")
        for row, method in enumerate(panels.names):
            y = bottom + (2 - row) * (height + row_gap)
            if col == 0:
                label(method_x, y + height / 2, method, 10.44, 90)
                label(axis_x, y + height / 2, panels.ylabel, 10.5, 90)
            ax = axes(x, y, side, height)
            panels.draw(ax, row, col)
            ax.tick_params(length=tick_length / SCALE, width=tick_width / SCALE, pad=tick_pad / SCALE,
                           labelsize=8.2 / SCALE, top=not si, right=not si,
                           left=not si or col == 0, bottom=not si or row == 2)

    if si:
        bar_ax = axes(width - right + 5, bottom + .3, 4.5, body - .6)
        bar, multiplier = panels.colorbar(fig, bar_ax, .023)
        label(width - right + 11.25, bottom + body + 5.9, multiplier, 7.45)
    else:
        bar_ax = axes(width - right + 6, bottom + .25, 4.4, body - .5)
        bar, multiplier = panels.colorbar(fig, bar_ax, 5 / (body - 10.5))
        label(width - right + 13.9, bottom + body + title_pad, multiplier, 7.45, va="baseline")
    bar.outline.set_linewidth(.5 / SCALE)
    bar_ax.tick_params(labelsize=8.2 / SCALE, pad=bar_pad / SCALE,
                       length=bar_length / SCALE, width=bar_width / SCALE,
                       top=False, bottom=False, left=False, right=True)
    fig.savefig(folder / "panels.pdf", dpi=dpi)
    plt.close(fig)


def save_page(folder, stem, figure, dpi):
    """Set the vector page to 150 mm, then rasterise that same PDF for the PNG."""
    width, bar = "150mm", ""
    if figure == "7":
        width = rf"\dimexpr 150mm-{BAR_WIDTH}bp\relax"
        bar = rf"\pdfximage width {BAR_WIDTH}bp {{bar.pdf}}\pdfrefximage\pdflastximage"
    title = rf"\pdfinfo{{/Title ({PDF_TITLES[figure]})}}" if figure in PDF_TITLES else ""
    (folder / "print.tex").write_text(rf"""
\pdfoutput=1 \pdfhorigin=0pt \pdfvorigin=0pt
{title}
\pdfximage width {width} {{panels.pdf}}
\setbox0=\hbox{{\pdfrefximage\pdflastximage{bar}}}
\pdfpagewidth=\wd0 \pdfpageheight=\ht0
\shipout\box0 \end
""")
    subprocess.run(["pdftex", "-interaction=batchmode", "-halt-on-error", "print.tex"],
                   cwd=folder, check=True, stdout=subprocess.DEVNULL)
    pdf = stem.with_suffix(".pdf")
    (folder / "print.pdf").replace(pdf)
    subprocess.run(["pdftoppm", "-r", str(dpi), "-singlefile", "-png", str(pdf), str(stem)],
                   check=True)


def render(figure):
    root = Path(os.getenv("MASH_BR_RUN_ROOT", Path(__file__).resolve().parents[1]))
    name = figure if figure.startswith("s") else f"fig{figure}"
    stem = root / "output/paper/figures" / name
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
        panels = Panels(figure, data)
    with plt.rc_context(), TemporaryDirectory(dir=stem.parent) as folder:
        setup_style()
        plt.rcParams["savefig.bbox"] = None
        folder = Path(folder)
        if figure == "7":
            draw_illuminated_torsion(panels, folder, NATIVE_WIDTH, SCALE)
        else:
            draw_grid(panels, folder)
        save_page(folder, stem, figure, 350 if panels.supplement else 600)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=LIMITS)
    render(parser.parse_args().figure)
