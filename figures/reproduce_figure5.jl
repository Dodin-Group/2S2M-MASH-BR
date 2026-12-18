"""Figure 5: Franck–Condon torsional Wigner distributions at x = 0."""
function figure5!(p)
    wigner_figure!(p, "fc", 5)
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [5]), 0))
end
