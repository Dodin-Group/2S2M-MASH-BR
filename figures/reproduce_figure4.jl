"""Figure 4: Franck–Condon tuning-mode Wigner distributions."""
function figure4!(p)
    wigner_figure!(p, "fc", 4)
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [4]), 0))
end
