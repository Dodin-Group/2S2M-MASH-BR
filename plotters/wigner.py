"""Render the full nuclear Wigner slice at the second CI from the phase-space arrays prepared in Julia."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from dynamics import plt, setup_style
from display import NEUTRAL, SignedPowerNorm, coordinate_extent


def panel_limit(field):
    # Round the largest absolute Wigner value up to a one-digit symmetric scale for this panel.
    maximum = float(np.abs(field).max())
    exponent = int(np.floor(np.log10(maximum))) if maximum else 0
    step = int(np.ceil(maximum / 10.**exponent - 1e-12)) if maximum else 1
    if step == 10:
        step, exponent = 1, exponent + 1
    limit = step * 10.**exponent
    return step, exponent, limit


def palette(torsion=False):
    colors = np.loadtxt(Path(__file__).with_name("wigner_palette.csv"), delimiter=",")
    mid = len(colors) // 2
    cream = np.rint(255 * np.asarray(NEUTRAL))
    if torsion:
        colors[mid-24:mid+1] = np.linspace(colors[mid-24], cream, 25)
        colors[mid:mid+25] = np.linspace(cream, colors[mid+24], 25)
        stops = np.r_[np.linspace(0, .5, mid+1), np.linspace(.5, 1, len(colors)-mid)[1:]]
        return LinearSegmentedColormap.from_list("torsion", list(zip(stops, colors/255)), N=4097)
    distance = np.abs(np.arange(len(colors)) - mid) / (mid / 8)
    taper = (1 + np.cos(np.pi * np.minimum(distance, 1))) / 2
    colors = np.clip(colors + taper[:, None] * (cream - colors[mid]), 0, 255)
    return LinearSegmentedColormap.from_list("wigner", colors / 255, N=4097)


def figure_directory():
    root = Path(os.getenv("MASH_BR_RUN_ROOT", Path(__file__).resolve().parents[1]))
    return Path(os.getenv("FIGURE_OUTPUT_DIR", root / "output/paper/figures"))


def save_wigner_page(tex, stem, dpi):
    """Typeset the 150 mm page, then rasterise that same PDF for the PNG."""
    subprocess.run(
        ["pdftex", "-interaction=batchmode", "-halt-on-error", tex.name],
        cwd=tex.parent, check=True, stdout=subprocess.DEVNULL,
    )
    pdf = stem.with_suffix(".pdf")
    tex.with_suffix(".pdf").replace(pdf)
    subprocess.run(["pdftoppm", "-r", str(dpi), "-singlefile", "-png", str(pdf), str(stem)], check=True)


def render(preparation, times, x_grid, px_grid, fields, stem):
    width = 150 * 72 / 25.4
    axis_label_size, multiplier_size = 10.5, 6.5
    left, right, gutter, bar_offset, row_gap = 26.9, 1., 25., 3.1, 3.
    stride = (width - left - right) / 4
    side = stride - gutter
    group_top = 23 + 3 * side + 2 * row_gap
    height = group_top + 13
    print_scale = width / 954.6897565998
    extent = coordinate_extent(x_grid, px_grid)
    methods = ("MASH", "BR" if preparation == "fc" else "PSBR", "SBR")
    x_label_offset = .0135 * 14.2 * 72 * print_scale
    with plt.rc_context():
        setup_style()
        plt.rcParams.update({'axes.linewidth': .55 / print_scale, 'savefig.bbox': None})
        fig = plt.figure(figsize=(width / (72 * print_scale), height / (72 * print_scale)))
        cmap = palette()

        def label(x, y, value, size, **kw):
            return fig.text(x / width, y / height, value, fontsize=size / print_scale, **kw)

        def axes(x, y, w, h):
            return fig.add_axes((x / width, y / height, w / width, h / height))

        for col, time_fs in enumerate(times):
            x0 = left + col * stride
            label(x0 + side / 2, group_top + 3, rf'$t={time_fs:g}\,\mathrm{{fs}}$',
                  9.5, ha='center', va='baseline')
            label(x0 + side / 2, 4.8, r'$p_x$', axis_label_size,
                  ha='center', va='baseline')
            for row, name in enumerate(methods):
                y0 = group_top - side - row * (side + row_gap)
                if col == 0:
                    label(8.6, y0 + side / 2, name, 10.44, rotation=90,
                          ha='center', va='center')
                    label(left - x_label_offset, y0 + side / 2, r'$x$', axis_label_size,
                          rotation=90, ha='center', va='center')
                field = fields[:, :, col, row]
                step, exponent, limit = panel_limit(field)
                ax = axes(x0, y0, side, side)
                pic = ax.imshow(field, extent=extent, origin='lower', aspect='auto',
                                cmap=cmap, norm=SignedPowerNorm(limit), interpolation='nearest')
                ax.set(xlim=(px_grid[0], px_grid[-1]), ylim=(x_grid[0], x_grid[-1]),
                       xticks=[-5, 0, 5], yticks=[-5, 0, 5])
                bottom_ticks = row == 2
                ax.tick_params(length=2.0 / print_scale, width=.5 / print_scale,
                               pad=1.15 / print_scale, labelsize=8.2 / print_scale, top=False,
                               right=False, left=col == 0, labelleft=col == 0,
                               bottom=bottom_ticks, labelbottom=bottom_ticks)
                if col == 0:
                    ax.yaxis.get_major_ticks()[1].label1.set_visible(False)

                bar_left = x0 + side + bar_offset
                cax = axes(bar_left, y0 + 2.3, 3.25, side - 14.0)
                cb = fig.colorbar(pic, cax=cax, ticks=[-limit, 0, limit],
                                  extend='both', extendfrac=.032)
                cb.set_ticklabels([rf'$-{step}$', '$0$', '$%d$' % step])
                cb.minorticks_off()
                cb.outline.set_linewidth(.5 / print_scale)
                cax.tick_params(labelsize=8.2 / print_scale, pad=1.25 / print_scale,
                                length=1.5 / print_scale, width=.45 / print_scale,
                                top=False, bottom=False, left=False, right=True)
                if exponent:
                    # Align the multiplier with the pointed end of its own panel's colour bar.
                    tip = bar_left + 3.25 / 2
                    y = y0 + side - 11.7 + .28 * multiplier_size
                    label(tip, y, r'$\times$', multiplier_size, ha='center', va='bottom')
                    label(tip + .31 * multiplier_size, y, rf'$10^{{{exponent}}}$',
                          multiplier_size, ha='left', va='bottom')

        stem.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=stem.parent) as folder:
            temp = Path(folder)
            fig.savefig(temp / 'panels.pdf', dpi=350 * print_scale, facecolor='white')
            # Reduce the vector page to 150 mm after TeX has typeset the labels at the paper's native
            # scale.
            (temp / 'final.tex').write_text(r'''
\pdfoutput=1 \pdfhorigin=0pt \pdfvorigin=0pt
\pdfximage width 150mm {panels.pdf}
\setbox0=\hbox{\pdfrefximage\pdflastximage}
\pdfpagewidth=\wd0 \pdfpageheight=\ht0
\shipout\box0 \end
''')
            save_wigner_page(temp / "final.tex", stem, 350)
        plt.close(fig)


def main(kind):
    out = figure_directory()
    with np.load(out / f"{kind}_wigner.npz", allow_pickle=False) as data:
        render(kind, data["times_fs"], data["x"], data["px"], data["wigner"],
               out / ("fig4" if kind == "fc" else "fig8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preparation", choices=("fc", "rad"))
    main(parser.parse_args().preparation)
