"""Figures 5 and 9. Integer torsional momenta at x = 0 on a common signed scale."""
import os
import subprocess
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.cm import ScalarMappable
from wigner import plt, setup_style, SignedPowerNorm, coordinate_extent, palette


def render(kind):
    run = Path(os.getenv("MASH_BR_RUN_ROOT", Path(__file__).resolve().parents[1]))
    out = Path(os.getenv("FIGURE_OUTPUT_DIR", run / "output/paper/figures"))
    with np.load(out / f"{kind}_torsion.npz") as data:
        p, phi, times, field = [data[key] for key in ("p_phi", "phi_deg", "times_fs", "wigner")]
    names = ("MASH", "BR" if kind == "fc" else "PSBR", "SBR")
    stem = "fig5" if kind == "fc" else "fig9"
    cmap = palette(torsion=True)
    limit = 0.05  # All panels in Figures 5 and 9 share limits of ±0.05 and a #FEFCF7 zero.
    norm = SignedPowerNorm(limit)
    extent = coordinate_extent(p, phi)
    setup_style()
    plt.rcParams["savefig.bbox"] = None
    # Match the native typesetting of Figure 3, with a 27 bp colour bar at print size.
    width_mm, native, bar_width = 150, 954.6897565998, 27
    scale = width_mm * 72 / 25.4 / native
    width = native - bar_width / scale
    left, top, bottom = 65., 34., 50.
    pw = (width - left - 5) / (4 + 3 * .075)
    ph = pw * .535
    body = (3 + 2 * .13) * ph
    height = bottom + body + top
    fig = plt.figure(figsize=(width/72, height/72), facecolor="white")

    def label(x, y, text, size):
        fig.text(x/width, y/height, text, fontsize=size, rotation=90, ha="center", va="center")

    for i, name in enumerate(names):
        y = bottom + (2-i) * ph * 1.13
        label(left - .048*14.2*72, y + ph/2 - (.7 if i == 1 else 0), name, 25.5)
        label(left - .0135*14.2*72, y + ph/2, r"$p_\phi$", 22.)
        for j, t in enumerate(times):
            x = left + j * pw * 1.075
            ax = fig.add_axes([x/width, y/height, pw/width, ph/height])
            ax.imshow(field[:, :, j, i], origin="lower", extent=extent, aspect="auto",
                      interpolation="nearest", norm=norm, cmap=cmap, rasterized=True)
            ax.set(xlim=(-90, 270), ylim=(-105, 105), xticks=[-50, 50, 150, 250], yticks=[-90, 0, 90])
            ax.tick_params(labelbottom=i == 2, labelleft=j == 0)
            if j == 0:
                ax.yaxis.get_major_ticks()[1].label1.set_visible(False)
            if i == 0:
                ax.text(.5, 1.075, rf"$t={int(t)}\,\mathrm{{fs}}$", transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=21.)
            if i == 2:
                ax.set_xlabel(r"$\phi$ (deg)", labelpad=2.)

    with TemporaryDirectory(dir=out) as temp:
        d = Path(temp)
        fig.savefig(d/"panels.pdf", dpi=650*scale, facecolor="white")
        plt.close(fig)
        height, bottom, body = height*scale, bottom*scale, body*scale
        fig = plt.figure(figsize=(bar_width/72, height/72), facecolor="white")
        cx = 5.3
        cax = fig.add_axes([cx/bar_width, (bottom+.6)/height, 4.5/bar_width, (body-1.2)/height])
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[-limit, 0, limit],
                           extend="both", extendfrac=.025)
        bar.minorticks_off()
        bar.set_ticklabels([r"$-5$", r"$0$", r"$5$"])
        bar.outline.set_linewidth(.48)
        cax.tick_params(labelsize=8.1, length=1.7, pad=1.5, width=.43, left=False, right=True,
                        top=False, bottom=False)
        fig.text((cx+6.8)/bar_width, (bottom+body+6.3)/height, r"$\times 10^{-2}$",
                 fontsize=7.45, ha="center", va="center")
        fig.savefig(d/"bar.pdf", dpi=650, facecolor="white")
        plt.close(fig)
        # Scale only the panel group. Keep the original colour bar at its print size.
        (d/'print.tex').write_text(r'''
\pdfoutput=1 \pdfhorigin=0pt \pdfvorigin=0pt
\pdfinfo{/Title (Torsional Wigner distributions at x = 0)}
\pdfximage width \dimexpr WIDTHmm-27bp\relax {panels.pdf}
\setbox0=\hbox{\pdfrefximage\pdflastximage}
\pdfximage width 27bp {bar.pdf}
\setbox1=\hbox{\box0\pdfrefximage\pdflastximage}
\pdfpagewidth=\wd1 \pdfpageheight=\ht1
\shipout\box1 \end
'''.replace('WIDTH',str(width_mm)))
        subprocess.run(["pdftex", "-interaction=batchmode", "-halt-on-error", "print.tex"],
                       cwd=d, check=True, stdout=subprocess.DEVNULL)
        (d/"print.pdf").replace(out/f"{stem}.pdf")
    subprocess.run(["pdftoppm", "-png", "-singlefile", "-r", "600", str(out/f"{stem}.pdf"),
                    str(out/stem)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preparation", choices=("fc", "rad"))
    render(parser.parse_args().preparation)
