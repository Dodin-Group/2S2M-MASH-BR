"""Figure 7: incoherent-radiation response, four coordinate maps and conditioned yields."""
function figure7!(p)
    snapshot_figure!(p, 7, "rad", "figure7_radiation")
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [7]), 0))
end
