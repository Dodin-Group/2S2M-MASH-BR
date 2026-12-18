"""Figure 9: excitation-conditioned torsional Wigner distributions at x = 0."""
function figure9!(p)
    wigner_figure!(p, "rad", 9)
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [9]), 0))
end
