"""Figure 5: dynamics-independent operator-action validation, using fixed projections."""
function figure5!(p)
    stage!(
        p,
        "render_fig5_data",
        julia(p, "scripts/readout.jl", "operator-action"),
        [data(p, "paper/figures/figure5_plot_data.npz")];
        sources = [
            "readout/OperatorAction.jl",
            "readout/Readout.jl",
            "TwoStateTwoMode.jl",
            "bath.jl",
            "readout/data/figure5_reference.npz",
            "scripts/readout.jl",
        ],
    )
    stage!(
        p,
        "render_fig5",
        python("plotters/plot_figure5.py"),
        [
            data(p, "paper/figures/fig5.$ext") for
            ext in ("pdf", "png")
        ];
        dependencies = ["render_fig5_data"],
        sources = ["plotters/plot_figure5.py"],
    )
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [5]), 0))
end
