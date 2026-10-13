"""Figure 1: all-parity vibronic spectrum and fixed-diabatic coordinate densities."""
function figure1!(p)
    need_structure!(p)
    # Structural eigenstates -> potential-energy cuts and coordinate maps -> figure.
    stage!(
        p,
        "figure1_data",
        julia(p, "scripts/run_quantum.jl", "figure1-data"),
        [data(p, "paper/derived/figure1_plot_data.npz")];
        dependencies = ["structure"],
        sources = ["scripts/run_quantum.jl", "TwoStateTwoMode.jl"],
    )
    command = `$(Base.julia_cmd()) --project=$(joinpath(BASE,"plotters")) --threads=$(p.settings["run"]["threads"]) plotters/plot_figure1.jl`
    stage!(
        p,
        "figure1",
        command,
        [data(p, "paper/figures/Figure1_vibronic_eigenstructure.$ext") for ext in ("pdf", "png")];
        dependencies = ["figure1_data"],
        sources = ["plotters/plot_figure1.jl"],
    )
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [1]), 0))
end
