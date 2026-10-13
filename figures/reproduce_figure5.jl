"""Figure 5: complete vibronic operator comparison using the superfidelity-derived metric."""
function figure5!(p)
    need_dynamics_basis!(p)
    need_phonon_factors!(p)
    for kind in ("fc", "rad")
        need_quantum!(p, kind)
        need_mash!(p, kind)
        need_operators!(p, kind)
    end
    stage!(
        p,
        "figure5_data",
        julia(p, "scripts/readout.jl", "figure5"),
        [data(p, "paper/figures/$(FIG5)_data.npz")];
        dependencies = ["fc_readout", "rad_readout"],
        sources = ["scripts/readout.jl", "readout/PlotData.jl"],
    )
    stage!(
        p,
        "figure5",
        python(
            "plotters/plot_figure5.py",
            "--payload",
            data(p, "paper/figures/$(FIG5)_data.npz"),
            "--output-dir",
            data(p, "paper/figures"),
        ),
        [data(p, "paper/figures/$FIG5.$ext") for ext in ("pdf", "png")];
        dependencies = ["figure5_data"],
        sources = ["plotters/plot_figure5.py"],
    )
end

if abspath(PROGRAM_FILE) == (@__FILE__) && (@__MODULE__) === Main
    using MashBR: PaperWorkflow
    exit(something(PaperWorkflow.main(ARGS; default_figures = [5]), 0))
end
