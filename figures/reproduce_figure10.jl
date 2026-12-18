"""Figure 10: complete vibronic operator comparison using the superfidelity-derived metric."""
function figure10!(p)
    need_dynamics_basis!(p)
    need_phonon_factors!(p)
    for kind in ("fc", "rad")
        need_quantum!(p, kind)
        need_mash!(p, kind)
        need_operators!(p, kind)
    end
    stage!(
        p,
        "render_fig10_data",
        julia(p, "scripts/readout.jl", "operator-distances"),
        [data(p, "paper/figures/$(FIG10)_data.npz")];
        dependencies = ["fc_readout", "rad_readout"],
        sources = ["scripts/readout.jl", "readout/PlotData.jl"],
    )
    stage!(
        p,
        "render_fig10",
        python(
            "plotters/plot_figure10.py",
            "--payload",
            data(p, "paper/figures/$(FIG10)_data.npz"),
            "--output-dir",
            data(p, "paper/figures"),
        ),
        [data(p, "paper/figures/fig10.$ext") for ext in ("pdf", "png")];
        dependencies = ["render_fig10_data"],
        sources = ["plotters/plot_figure10.py"],
    )
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [10]), 0))
end
