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
    )
    render_figure!(p, 2)
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [2]), 0))
end
