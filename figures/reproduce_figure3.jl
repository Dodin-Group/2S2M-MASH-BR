"""Figure 3: dynamics-independent operator-action validation, using fixed projections."""
function figure3!(p)
    stage!(
        p,
        "figure3_data",
        julia(p, "scripts/readout.jl", "figure3"),
        [data(p, "paper/figures/figure3_plot_data.npz")];
        sources = [
            "readout/OperatorAction.jl",
            "readout/Readout.jl",
            "TwoStateTwoMode.jl",
            "bath.jl",
            "readout/data/figure3_reference.npz",
            "scripts/readout.jl",
        ],
    )
    stage!(
        p,
        "figure3",
        python("plotters/plot_figure3.py"),
        [
            data(p, "paper/figures/figure3_operator_validation_matrix_and_coordinate.$ext") for
            ext in ("pdf", "png")
        ];
        dependencies = ["figure3_data"],
        sources = ["plotters/plot_figure3.py"],
    )
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [3]), 0))
end
