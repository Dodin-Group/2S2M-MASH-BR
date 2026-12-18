"""Figure 8: tuning-mode Wigner distributions of the full illuminated state."""
function figure8!(p)
    wigner_figure!(p, "rad", 8)
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [8]), 0))
end
