"""Figure 2: FC propagation, four coordinate snapshots, and yields to the requested horizon."""
function figure2!(p)
    need_dynamics_basis!(p)
    need_phonon_factors!(p)
    need_quantum!(p, "fc")
    need_mash!(p, "fc")
    # A combined run consumes FC's Figure 5 records before collecting radiation.
    p.operators && need_operators!(p, "fc")

    # Saved coordinate densities and yield moments -> four snapshots and curves.
    stem="Figure2_FC_dynamics"
    stage!(
        p,
        "figure2_data",
        julia(p, "scripts/readout.jl", "fc"),
        [data(p, "paper/figures/$stem.npz")];
        dependencies = ["fc_quantum", "fc_mash"],
        sources = ["scripts/readout.jl", "readout/PlotData.jl"],
    )
    stage!(
        p,
        "figure2",
        python("plotters/plot_figure2.py"),
        [data(p, "paper/figures/$stem.$ext") for ext in ("pdf", "png")];
        dependencies = ["figure2_data"],
        sources = ["plotters/plot_figure2.py", "plotters/dynamics.py", "plotters/display.py"],
    )
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [2]), 0))
end
