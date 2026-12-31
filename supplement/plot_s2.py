"""Figure S2. Parity-resolved density of states and Condon strength."""

import numpy as np
from plot_common import load, plt, save, setup_style


def diagnostics(data):
    energy = data["energies"] * data["ev_to_cm"].item()
    excited = energy > 0
    positive = excited & (data["parity"] > 0)
    edges = np.linspace(0, energy.max(), 601)
    widths = np.diff(edges)
    # Use the full excited-state count for both cumulative DOS curves.
    total = excited.sum()
    counts = np.histogram(energy[excited], bins=edges)[0]
    plus = np.histogram(energy[positive], bins=edges)[0]
    strength = data["strengths"][positive]
    density = np.histogram(energy[positive], bins=edges, weights=strength)[0] / widths
    weighted = np.cumsum(plus * density)
    if weighted[-1] <= 0:
        raise ValueError("The positive-parity spectrum has zero Condon strength")
    return (edges, density / density.max(), counts.cumsum() / total,
            plus.cumsum() / total, weighted / weighted[-1])


def render(data):
    setup_style(compact=True)
    edges, strength, all_dos, plus_dos, optical = diagnostics(data)
    centres = (edges[:-1] + edges[1:]) / 2
    cutoff = data["cutoff"].item()
    # Preserve the manuscript crop and leave room for the smaller type.
    fig, ax = plt.subplots(figsize=(5.8044, 2.6859))
    histogram = ax.bar(centres, strength, width=np.diff(edges), color="0.6",
                       alpha=0.13, edgecolor="black", lw=0.28, zorder=1)
    condon, = ax.plot(centres, strength, color="#CC4C02", lw=0.9, zorder=3)
    weighted, = ax.plot(centres, optical, color="#1B9E77", lw=0.82, zorder=4)
    removed = ax.fill_between(centres, plus_dos, all_dos, color="#BEB4CF",
                              alpha=0.42, lw=0, zorder=1.6)
    total, = ax.plot(centres, all_dos, color="0.38", lw=0.9, ls="--", zorder=3.1)
    plus, = ax.plot(centres, plus_dos, color="#00CFEA", lw=1.15, zorder=3.2)
    line = ax.axvline(cutoff * data["ev_to_cm"].item(), color="black", lw=1, ls=":")
    ax.legend(
        [condon, weighted, total, plus, removed, line, histogram],
        [r"$\widetilde n(\omega)=A(\omega)/\max_{\omega'}A(\omega')$",
         r"$\widetilde P_a(\omega)="
         r"\frac{\int_0^{\omega}\rho(\omega')A(\omega')\,d\omega'}"
         r"{\int_0^{\omega_{\max}}\rho(\omega')A(\omega')\,d\omega'}$",
         "Cumulative DOS", "Positive-Parity Cumulative DOS", "Negative-Parity DOS Removed",
         f"{cutoff:g}eV Energy Truncation", r"$A_{\mathrm{raw}}(\omega)$ Histogram"],
        loc="upper left", facecolor="white", edgecolor="0.2", framealpha=0.9,
        handlelength=4.15, borderpad=0.34, labelspacing=0.46, handletextpad=0.67,
        borderaxespad=0.61,
    )
    ax.set(xlim=(0, edges[-1]), ylim=(0, 1), xlabel=r"$\omega\ (\mathrm{cm}^{-1})$",
           ylabel="Normalized Weight")
    ax.tick_params(pad=4.7)
    fig.subplots_adjust(left=0.09944, right=0.98019, bottom=0.20435, top=0.94488)
    return fig


if __name__ == "__main__":
    data = load("s2")
    cutoff = data["cutoff"].item()
    mask = (data["parity"] > 0) & (data["energies"] > 0)
    strength = data["strengths"][mask]
    fraction = strength[data["energies"][mask] <= cutoff].sum() / strength.sum()
    production = data["production"]
    print(f"Positive-parity Condon strength through {cutoff:g} eV = {fraction:.3%}")
    print(f"Production grid at or below cutoff = {(production <= cutoff).sum()} states")
    print(f"Retained edge = {production[-2]:.6f} eV, next = {production[-1]:.6f} eV")
    save(render(data), "s2")
