"""Figure 4: incoherent-radiation response, four coordinate maps and conditioned yields."""
function figure4!(p)
    need_dynamics_basis!(p)
    need_phonon_factors!(p)
    need_quantum!(p, "rad")
    need_mash!(p, "rad")
    p.operators && need_operators!(p, "rad")

    # Signed radiation-response densities and conditioned yields -> Figure 4.
    stem="Figure4_radiation"
    stage!(
        p,
        "figure4_data",
        julia(p, "scripts/readout.jl", "rad"),
        [data(p, "paper/figures/$stem.npz")];
        dependencies = ["rad_quantum", "rad_mash"],
        sources = ["scripts/readout.jl", "readout/PlotData.jl"],
    )
    stage!(
        p,
        "figure4",
        python("plotters/plot_figure4.py"),
        [data(p, "paper/figures/$stem.$ext") for ext in ("pdf", "png")];
        dependencies = ["figure4_data"],
        sources = ["plotters/plot_figure4.py", "plotters/dynamics.py", "plotters/display.py"],
    )
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [4]), 0))
end
