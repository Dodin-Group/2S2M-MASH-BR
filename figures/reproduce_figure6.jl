"""Figure 6: FC and radiative preparation operators from fixed DVR projections."""
function figure6!(p)
    stage!(
        p,
        "render_fig6_data",
        julia(p, "scripts/readout.jl", "operator-action"),
        [data(p, "paper/figures/figure6_plot_data.npz")];
        extra_source = "readout/data/figure6_reference.npz",
    )
    render_figure!(p, 6)
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [6]), 0))
end
