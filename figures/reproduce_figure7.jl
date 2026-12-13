"""Figure 7: tuning-mode Wigner distributions of the full illuminated state."""
function figure7!(p)
    wigner_figure!(p, "rad", 7)
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [7]), 0))
end
