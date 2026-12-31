"""Figure S1. Cumulative reorganisation energy and signed discretisation error."""

from plot_common import finish_panels, legend, load, plt, save, setup_style


def render(data):
    setup_style()
    u, counts, errors = data["u"], data["counts"], data["errors"]
    selected = data["selected"].item()
    if selected not in counts:
        raise ValueError("The selected bath size must be in the S1 sweep")
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.52))
    a.plot(u, data["continuum"], color="#897FB5", label="Continuous", lw=2.2,
           linestyle=(0, (4, 2.8)), zorder=5)
    green = "#1B9E77"
    colors = iter(["#E6AB02", "#555555", "#2878B5", "#7B3294", "#D62728", "#95624A"])
    for n, curve in zip(counts, data["curves"].T):
        color = green if n == selected else next(colors)
        a.plot(u, curve, label=rf"$N={n}$ modes", lw=1, color=color)
    a.set_title("Cumulative reorganisation energy", pad=5)
    a.set(xlabel=r"$\omega/\omega_c$", ylabel=r"$\Lambda(\omega)$", xlim=(0, 1.1 * u[-1]))
    a.set_ylim(bottom=0)
    legend(a)

    other = counts != selected
    error = errors[~other].item()
    b.plot(counts, errors, "-", color="#555555", lw=1.8)
    b.plot(counts[other], errors[other], "o", color="#555555", ms=4.8, mfc="white")
    b.plot(selected, error, "o", color=green, ms=6.2, zorder=4)
    b.annotate(rf"$N={selected}$", (selected, error), xytext=(12, 9),
               textcoords="offset points", color=green, fontsize=11)
    b.set(xlabel="Number of Modes", ylabel=r"$\epsilon_\mathrm{total}$",
          xscale="log", yscale="log")
    b.set_title("Convergence of Discretisation", pad=5)
    for axis in (a, b):
        axis.tick_params(which="minor", direction="in", top=True, right=True,
                         length=2.3, width=0.7)
    finish_panels(fig, (a, b))
    return fig


if __name__ == "__main__":
    save(render(load("s1")), "s1")
