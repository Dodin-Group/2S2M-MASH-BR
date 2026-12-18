"""Figure 3: FC propagation, four coordinate snapshots, and yields to the requested horizon."""
function figure3!(p)
    snapshot_figure!(p, 3, "fc", "figure3_fc_dynamics")
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [3]), 0))
end
