"""Figure 7: incoherent-radiation response, four coordinate maps and conditioned yields."""
function figure7!(p)
    need_dynamics_basis!(p)
    need_phonon_factors!(p)
    need_quantum!(p, "rad")
    need_mash!(p, "rad")
    p.operators && need_operators!(p, "rad")

    # Plot ground-subtracted optical gain/depletion and the excitation-conditioned yield.
    stem="figure7_radiation"
    stage!(
        p,
        "render_fig7_data",
        julia(p, "scripts/readout.jl", "rad"),
        [data(p, "paper/figures/$stem.npz")];
        dependencies = ["rad_quantum", "rad_mash"],
        sources = ["scripts/readout.jl", "readout/PlotData.jl"],
    )
    stage!(
        p,
        "render_fig7",
        python("plotters/plot_figure7.py"),
        [data(p, "paper/figures/fig7.$ext") for ext in ("pdf", "png")];
        dependencies = ["render_fig7_data"],
        sources = ["plotters/plot_figure7.py", "plotters/dynamics.py", "plotters/display.py"],
    )
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [7]), 0))
end
