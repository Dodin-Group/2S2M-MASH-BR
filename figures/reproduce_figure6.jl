"""Figure 6: FC and radiative preparation operators from fixed DVR projections."""
function figure6!(p)
    stage!(
        p,
        "render_fig6_data",
        julia(p, "scripts/readout.jl", "operator-action"),
        [data(p, "paper/figures/figure6_plot_data.npz")];
        sources = [
            "readout/OperatorAction.jl",
            "readout/Readout.jl",
            "TwoStateTwoMode.jl",
            "bath.jl",
            "readout/data/figure6_reference.npz",
            "scripts/readout.jl",
        ],
    )
    stage!(
        p,
        "render_fig6",
        python("plotters/plot_figure6.py"),
        [
            data(p, "paper/figures/fig6.$ext") for
            ext in ("pdf", "png")
        ];
        dependencies = ["render_fig6_data"],
        sources = ["plotters/plot_figure6.py"],
    )
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [6]), 0))
end
