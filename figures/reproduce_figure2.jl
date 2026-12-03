"""Figure 2: all-parity vibronic spectrum and fixed-diabatic coordinate densities."""
function figure2!(p)
    need_structure!(p)
    # Resolve the structural eigenstates into potential cuts and sheet densities.
    stage!(
        p,
        "render_fig2_data",
        julia(p, "scripts/run_quantum.jl", "eigenstructure"),
        [data(p, "paper/derived/figure2_plot_data.npz")];
        dependencies = ["structure"],
        sources = ["scripts/run_quantum.jl", "TwoStateTwoMode.jl"],
    )
    command = `$(Base.julia_cmd()) --project=$(joinpath(BASE,"plotters")) --threads=$(p.settings["run"]["threads"]) plotters/plot_figure2.jl`
    stage!(
        p,
        "render_fig2",
        command,
        [data(p, "paper/figures/fig2.$ext") for ext in ("pdf", "png")];
        dependencies = ["render_fig2_data"],
        sources = ["plotters/plot_figure2.jl"],
    )
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [2]), 0))
end
