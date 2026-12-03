using Test, MashBR, LinearAlgebra, Random, TOML, NPZ
using MashBR: Settings, TwoStateTwoMode, Bath, Launch, Readout, PaperWorkflow

const ROOT = dirname(@__DIR__)
BLAS.set_num_threads(1)

module Collector
include("../scripts/mash_collect.jl")
end

@testset "Repeatable individual MASH paths" begin
    config = Settings.load_settings()
    kinds = (:fc, :rad, :fc, :rad)
    archives = [zeros(k == :fc ? 8 : 12, 13, 64) for k in kinds]
    moments = Vector{Any}(undef, 4)
    Threads.@threads for i = 1:4
        moments[i] = Collector.one_block(
            config,
            kinds[i],
            1.0,
            12,
            collect(0:12),
            64,
            1,
            20260913,
            archives[i],
        )
    end
    for i = 1:2
        @test isequal(archives[i], archives[i+2])
        @test isequal(moments[i], moments[i+2])
        @test all(isfinite, archives[i][:, end, :])
    end
end

@testset "Settings and dependency planning" begin
    settings = Settings.load_settings()
    @test Settings.config_from_dict(settings).phonon.modes_per_channel == 80
    @test 1 <= settings["run"]["threads"] <= 8
    bad = deepcopy(settings)
    bad["phonon"]["modse_per_channel"] = pop!(bad["phonon"], "modes_per_channel")
    @test_throws ErrorException Settings.config_from_dict(bad)
    @test PaperWorkflow.parse_options(String[]).figures == collect(2:8)
    for mask = 1:127
        figures = [n for n = 2:8 if mask & (1 << (n-2)) != 0]
        p = PaperWorkflow.make_plan(settings, figures, tempdir())
        @test length(p.stages) == length(unique(s.name for s in p.stages))
        @test ("structure" in keys(p.signatures)) == (2 in figures)
        @test ("fc_mash" in keys(p.signatures)) == any(in(figures),(3,4,8))
        @test ("rad_mash" in keys(p.signatures)) == any(in(figures),(6,7,8))
        @test p.operators == (8 in figures)
    end
    single = PaperWorkflow.make_plan(settings, [3], tempdir())
    full = PaperWorkflow.make_plan(settings, collect(2:8), tempdir())
    @test single.signatures["dynamics"] == full.signatures["dynamics"]
    @test PaperWorkflow.is_paper_settings(settings)
    mktempdir() do dir
        changed = deepcopy(settings)
        changed["run"]["trajectories"] = 4000
        config = joinpath(dir, "custom.toml")
        open(io -> TOML.print(io, changed), config, "w")
        options = PaperWorkflow.parse_options(["--config", config, "--figure", "3"])
        @test occursin("custom_", options.root)
        changed["model"]["lambda"] *= 2
        open(io -> TOML.print(io, changed), config, "w")
        @test_throws ErrorException PaperWorkflow.parse_options([
            "--config",
            config,
            "--figure",
            "5",
        ])
    end
    for (fig,kind) in [(4,"fc"),(7,"rad")]
        options = PaperWorkflow.parse_options(["--figure",string(fig),"--snapshots","0,1,2,3"])
        @test options.settings["figures"][kind*"_snapshots_fs"] == [0,1,2,3]
    end
    for args in (["--figure", "9"], ["--snapshots", "0,1,2,3"], ["--threads", "0"], ["--unknown"])
        @test_throws Exception PaperWorkflow.parse_options(args)
    end
end

@testset "Exact coordinate snapshots and regular operator cadence" begin
    s = Settings.time_schedule(27.0, 2.0, 1.0; snapshots = [5.0, 25.0])
    @test 25 in s.saved_steps
    @test s.times_fs[s.step_to_frame[25]] == 25
    @test last(s.times_fs) == 27
    @test !(25 in Settings.time_schedule(27.0, 2.0, 1.0).saved_steps)
    @test_throws ErrorException Settings.time_schedule(10.0, 2.0, 1.0; snapshots = [2.5])
end

@testset "Molecular and bath invariants" begin
    raw = Settings.load_settings()
    cfg = Settings.config_from_dict(raw)
    m = Bath.MolecularBath(raw)
    params = TwoStateTwoMode.model_params(cfg)
    for x in (-2.3, 0.0, 1.7), phi in (-1.0, 0.0, 4.0)
        v0, v01, v1 = TwoStateTwoMode.diabatic_terms(params, [x, phi])
        k, d = TwoStateTwoMode.molecular_terms(m, [x, phi])
        @test isapprox(k, (v0-v1)/2; atol = 1e-14)
        @test d == v01
    end
    continuum = Bath.continuum_phonon_config(cfg)
    @test continuum.xbath.beta == m.beta
    raw["grid"]["nx"] = 8
    raw["grid"]["nphi"] = 22
    raw["basis"]["expected_states"] = 40
    raw["basis"]["structural_states"] = 120
    small = Settings.config_from_dict(raw)
    basis = TwoStateTwoMode.compute_dynamic_basis(small)
    @test basis.maximum_residual < 1e-10
    @test basis.maximum_orthogonality_error < 1e-10
    rho = Launch.fc_initial_density(small, basis).rho
    @test isapprox(tr(rho), 1.0; atol = 1e-14)
    @test ishermitian(rho)
    factors = Bath.br_factor_payload(small, basis)
    @test maximum(abs, sum(factors["W_rate"]; dims = 1)) < 1e-12
    ops = Bath.factorized_operators(
        Bath.BRFactorCache((factors[string(f)] for f in fieldnames(Bath.BRFactorCache))...),
    )
    derivative = similar(rho)
    Bath.PollardFriesner.apply_factorized_br_rhs!(
        derivative,
        rho,
        ops,
        Bath.PollardFriesner.BRWorkspace(40),
    )
    @test abs(tr(derivative)) < 1e-12
    @test maximum(abs, derivative - derivative') < 1e-12
    original_trace = tr(rho)
    Bath.LawsonDriver.propagate_density_matrix_lawson!(
        rho,
        (dr, r) -> Bath.PollardFriesner.apply_factorized_br_rhs!(
            dr,
            r,
            ops,
            Bath.PollardFriesner.BRWorkspace(40),
        ),
        ops.omega;
        dt = 1/Settings.HBAR_EV_FS,
        nt = 2,
        snap_index = Dict{Int,Int}(),
        snapshot_callback = (args...)->nothing,
    )
    @test isapprox(tr(rho), original_trace; atol = 1e-12)
end

@testset "Independent Figure 5" begin
    result = Readout.compute_figure3_operators(joinpath(ROOT, "readout/data/figure5_reference.npz"))
    @test size(result["matrices"]) == (5, 856, 856)
    @test all(isfinite, result["matrices"])
    @test all(isfinite, result["coordinate_panels_signed"])
end

@testset "Full Wigner slice retains the ground and traces both diabatic sheets" begin
    model = Settings.config_from_dict(Settings.load_settings()).model
    phi = collect(range(0,2pi;length=9))[1:end-1]
    x = [-1., 1.]
    # Constant torsional amplitudes interpolate exactly between Fourier DVR nodes.
    vecs = zeros(32,2)
    vecs[1:8,1] .= 1/sqrt(8)
    vecs[25:32,2] .= 1/sqrt(8)
    sheets = Readout.ci_vectors(x,phi,vecs,model)
    @test Readout.ci_kernel(sheets, [1. 0; 0 0]) ≈ [1. 0; 0 0]/(2pi)
    @test Readout.ci_kernel(sheets, [.75 .1im; -.1im .25]) ≈ [.75 0; 0 .25]/(2pi)
    @test_throws ErrorException Readout.ci_kernel(sheets, zeros(2,2))
end

@testset "Forward tuning Wigner transform" begin
    # A single sinc basis state gives 1/π at its centre and zero at the momentum cutoff.
    nodes = [0.,1.]
    q, p = [0.,0.5], [-pi,-1.,0.,1.,pi]
    kernels = zeros(ComplexF64,2,2,2)
    kernels[1,1,1] = 1
    kernels[1,2,2], kernels[2,1,2] = im,-im
    field = Readout.tuning_wigner(nodes,kernels,q,p)
    @test field[1,3,1] ≈ 1/pi
    @test all(iszero, field[:,[1,end],:])
    # At the pair midpoint an imaginary coherence is odd in momentum; its sign tests the phase.
    @test field[2,4,2] ≈ -2sin(1)*(pi-1)/pi^2
    @test field[2,2,2] ≈ -field[2,4,2]
    kernels[2,1,2] = 0
    @test_throws ErrorException Readout.tuning_wigner(nodes,kernels,q,p)
end

@testset "Configured optical-ground projection" begin
    rng = MersenneTwister(91)
    operators = ntuple(3) do _
        a = randn(rng, ComplexF64, 5, 5)
        a * a'
    end
    untouched = deepcopy(operators)
    for ground_index in (1, 3, 5)
        excited = setdiff(1:5, ground_index)
        expected, _ =
            Readout.evaluate_superfidelity_metric((a[excited, excited] for a in operators)...)
        actual, audit = Readout.evaluate_superfidelity_metric(operators...; ground_index)
        @test actual == expected
        @test audit["optical_ground_index_1based"] == ground_index
    end
    @test operators == untouched
    for ground_index in (0, 6, 1.5)
        @test_throws ErrorException Readout.evaluate_superfidelity_metric(
            operators...;
            ground_index,
        )
    end
    @test_throws ErrorException Readout.evaluate_superfidelity_metric(
        operators[1],
        operators[2],
        operators[3][1:4, 1:4];
        ground_index = 3,
    )
end

# Opt in to the renderer and solver smoke test using a small trajectory ensemble.
if get(ENV, "MASH_BR_SMOKE", "0") == "1"
    @testset "Small end-to-end FC figures and radiative Wigner figure" begin
        mktempdir() do out
            cmd = `$(Base.julia_cmd()) --project=$ROOT $ROOT/run.jl --figures 3,4,5,7 --trajectories 4000 --threads 2 --end-fs 20 --fc-snapshots 0,5,12,20 --rad-snapshots 0,5,12,20 --output $out`
            @test success(cmd)
            for file in
                ("fig3.pdf", "fig4.pdf", "fig5.pdf", "fig7.pdf")
                @test filesize(joinpath(out, "output/paper/figures", file)) > 1000
            end
            @test isfile(joinpath(out, "audit/environment.json"))
        end
    end
end
