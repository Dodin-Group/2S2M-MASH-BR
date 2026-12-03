"""Figure 3: FC propagation, four coordinate snapshots, and yields to the requested horizon."""
function figure3!(p)
    need_dynamics_basis!(p)
    need_phonon_factors!(p)
    need_quantum!(p, "fc")
    need_mash!(p, "fc")
    # Finish the FC operator comparison before starting radiation to release its temporary
    # trajectories.
    p.operators && need_operators!(p, "fc")

    # Plot the FC coordinate densities at the selected times with the conditioned yield.
    stem="figure3_fc_dynamics"
    stage!(
        p,
        "render_fig3_data",
        julia(p, "scripts/readout.jl", "fc"),
        [data(p, "paper/figures/$stem.npz")];
        dependencies = ["fc_quantum", "fc_mash"],
        sources = ["scripts/readout.jl", "readout/PlotData.jl"],
    )
    stage!(
        p,
        "render_fig3",
        python("plotters/plot_figure3.py"),
        [data(p, "paper/figures/fig3.$ext") for ext in ("pdf", "png")];
        dependencies = ["render_fig3_data"],
        sources = ["plotters/plot_figure3.py", "plotters/dynamics.py", "plotters/display.py"],
    )
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [3]), 0))
end
