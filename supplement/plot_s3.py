"""Figure S3. Continuous convergence of the positive-parity DVR spectrum."""

import numpy as np
from plot_common import finish_panels, legend, load, plt, save, setup_style


def converged_energy(candidate, reference):
    """Stop at the first violation of the one-percent cumulative count bound."""
    mesh = np.linspace(0, min(candidate[-1], reference[-1]), 50001)
    counts = np.searchsorted(candidate, mesh, side="right")
    target = np.searchsorted(reference, mesh, side="right")
    error = np.abs(counts - target) / np.maximum(target, 1)
    valid = np.maximum.accumulate(error) <= 0.01
    return mesh[valid][-1] if valid.any() else 0.0


def render(data):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.52), sharey=True)
    sweeps = (data["x_sweep"], data["phi_sweep"])
    upper = max(sweep[-1, -1] for sweep in sweeps)
    cases = [(data["nx"], "x", r"$N_\phi=240$"), (data["nphi"], r"\phi", r"$N_x=48$")]
    for ax, sweep, selected, (sizes, label, fixed) in zip(axes, sweeps, data["selected"], cases):
        if sweep.shape != (2000, len(sizes)) or np.any(np.diff(sweep, axis=0) < 0):
            raise ValueError("S3 requires 2,000 sorted positive-parity levels per grid")
        reference = sweep[:, -1]
        values = sizes[:-1]
        converged = np.array([converged_energy(e, reference) for e in sweep[:, :-1].T])
        ax.plot(values, converged, color="#555555", lw=1.8, marker="o", ms=4.8, mfc="white")
        ax.axvline(selected, color="#D55E00", ls=":", lw=1.2)
        ax.plot(selected, converged[values == selected].item(), "o", color="#D55E00",
                ms=6.2, mec="black", mew=0.8, label="Selected Size")
        ax.axhline(data["edge"].item(), color="#2878B5", ls="-.", lw=1.2,
                   label=f"{data['cutoff'].item():g} eV Truncation")
        ax.axhline(reference[-1], color="#1B9E77", ls="--", lw=1.2, label="Reference Truncation")
        ax.text(0.04, 0.84, fixed, transform=ax.transAxes, fontsize=11)
        ax.set_title(rf"${label}$-grid convergence", pad=5)
        ax.set(ylim=(0, upper * 1.07), xlabel=rf"$N_{label}$", xticks=values)
    axes[0].set_ylabel("Converged energy range (eV)")
    legend(axes[1])
    finish_panels(fig, axes, sharey=True)
    return fig


if __name__ == "__main__":
    save(render(load("s3")), "s3")
