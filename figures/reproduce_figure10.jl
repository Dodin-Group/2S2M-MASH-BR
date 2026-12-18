"""Figure 10: complete vibronic operator comparison using the superfidelity-derived metric."""
function figure10!(p)
    for kind in ("fc", "rad")
        need_preparation!(p, kind)
    end
    stage!(
        p,
        "render_fig10_data",
        julia(p, "scripts/readout.jl", "operator-distances"),
        [data(p, "paper/figures/$(FIGURE10_STEM)_data.npz")];
        dependencies = ["fc_readout", "rad_readout"],
    )
    render_figure!(p, 10)
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [10]), 0))
end
