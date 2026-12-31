"""Figure 7. Full illuminated torsional distributions at x = 0, including the ground state."""

from dynamics import plt


BAR_WIDTH = 27  # PostScript points at final print size


def draw_illuminated_torsion(panels, folder, native_width, scale):
    """Typeset the panel group at native size and its colour bar at print size."""
    width = native_width - BAR_WIDTH / scale
    left, top, bottom = 65., 34., 50.
    pw = (width - left - 5) / (4 + 3 * .075)
    ph = pw * .535
    body = (3 + 2 * .13) * ph
    height = bottom + body + top
    fig = plt.figure(figsize=(width / 72, height / 72))

    def label(x, y, text, size):
        fig.text(x / width, y / height, text, fontsize=size, rotation=90, ha="center", va="center")

    for row, name in enumerate(panels.names):
        y = bottom + (2 - row) * ph * 1.13
        label(left - .048 * 14.2 * 72, y + ph / 2 - (.7 if row == 1 else 0), name, 25.5)
        label(left - .0135 * 14.2 * 72, y + ph / 2, panels.ylabel, 22.)
        for col, time in enumerate(panels.times):
            x = left + col * pw * 1.075
            ax = fig.add_axes([x / width, y / height, pw / width, ph / height])
            panels.draw(ax, row, col, rasterized=True)
            if row == 0:
                ax.text(.5, 1.075, rf"$t={time:g}\,\mathrm{{fs}}$", transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=21.)
            if row == 2:
                ax.set_xlabel(r"$\phi$ (deg)", labelpad=2.)
    fig.savefig(folder / "panels.pdf", dpi=650 * scale)
    plt.close(fig)

    height, bottom, body = height * scale, bottom * scale, body * scale
    fig = plt.figure(figsize=(BAR_WIDTH / 72, height / 72))
    cx = 5.3
    cax = fig.add_axes([cx / BAR_WIDTH, (bottom + .6) / height, 4.5 / BAR_WIDTH, (body - 1.2) / height])
    bar, multiplier = panels.colorbar(fig, cax, .025)
    bar.outline.set_linewidth(.48)
    cax.tick_params(labelsize=8.1, length=1.7, pad=1.5, width=.43, left=False, right=True,
                    top=False, bottom=False)
    fig.text((cx + 6.8) / BAR_WIDTH, (bottom + body + 6.3) / height, multiplier,
             fontsize=7.45, ha="center", va="center")
    fig.savefig(folder / "bar.pdf", dpi=650)
    plt.close(fig)
