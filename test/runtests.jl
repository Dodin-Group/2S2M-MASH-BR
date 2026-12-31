using Test, MashBR, LinearAlgebra, Random, TOML
using MashBR: Settings, TwoStateTwoMode, Bath, Launch, Readout, PaperWorkflow

const ROOT = dirname(@__DIR__)
BLAS.set_num_threads(1)

module Replot
include("../plot.jl")
end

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
        live = isfinite.(archives[i][1,end,:])
        @test i == 1 ? all(live) : any(live) && !all(live)
        @test all(isfinite, archives[i][:,end,live])
        @test all(isnan, archives[i][:,:, .!live])
    end
end

@testset "Settings and dependency planning" begin
    settings = Settings.load_settings()
    @test Settings.config_from_dict(settings).phonon.modes_per_channel == 80
    @test 1 <= settings["run"]["threads"] <= 8
    bad = deepcopy(settings)
    bad["phonon"]["modse_per_channel"] = pop!(bad["phonon"], "modes_per_channel")
    @test_throws ErrorException Settings.config_from_dict(bad)
    default = PaperWorkflow.parse_options(String[])
    @test default.figures == ["fig1","fig3","fig4","fig5","fig6","fig7","fig8"]
    @test Replot.plot_options(String[]).figures == default.figures
    for mask in 1:255
        figures = [n for n in 1:8 if mask & (1 << (n-1)) != 0]
        p = PaperWorkflow.make_plan(settings, figures, tempdir())
        @test length(p.stages) == length(unique(s.name for s in p.stages))
        @test haskey(p.signatures,"structure") == (1 in figures)
        @test haskey(p.signatures,"fc_mash") == any(in(figures), (3,4,5,8))
        @test haskey(p.signatures,"rad_mash") == any(in(figures), (6,7,8))
        @test p.operators == (8 in figures)
    end
    single = PaperWorkflow.make_plan(settings, [3], tempdir())
    full = PaperWorkflow.make_plan(settings, default.figures, tempdir())
    @test single.signatures["dynamics"] == full.signatures["dynamics"]
    @test [s.name for s in full.stages if startswith(s.name,"render_")] == "render_" .* default.figures
    @test PaperWorkflow.requested_views(full,"fc") == ["ci","torsion"]
    @test PaperWorkflow.requested_views(full,"rad") == ["torsion"]
    long = PaperWorkflow.parse_options(["--figure","S4"])
    @test long.settings["dynamics"]["rad_end_fs"] == 3000
    @test !PaperWorkflow.make_plan(long.settings, long.figures, tempdir()).operators
    @test PaperWorkflow.parse_options(["--figures","1, S5,1"]).figures == ["fig1","s5"]
    @test Readout.wigner_times(:fc, [0,20,70,100], 150, [:cis]) == [0,20,70,100,150]
    @test Readout.wigner_times(:rad, [25,50,100,200], 250, [:ci]) == [0,25,50,100,200]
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
        @test PaperWorkflow.parse_options(["--config",config,"--figure","6"]).settings["model"] == changed["model"]
    end
    for (fig, kind) in [(4, "fc"), (5, "fc"), (7, "rad")]
        options = PaperWorkflow.parse_options(["--figure",string(fig),"--snapshots","0,1,2,3"])
        @test options.settings["figures"][kind*"_snapshots_fs"] == [0,1,2,3]
    end
    for args in (["--figure","9"], ["--figure","s8"], ["--figures","s4,3"],
                 ["--figure","s5","--snapshots","0,10,20,150"],
                 ["--figure","s6","--snapshots","0,10,20,100"],
                 ["--snapshots", "0,1,2,3"], ["--threads", "0"], ["--unknown"])
        @test_throws Exception PaperWorkflow.parse_options(args)
    end
end

@testset "Snapshot times and saved operator intervals" begin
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

@testset "Full Wigner slice retains the ground and traces both diabatic sheets" begin
    model = Settings.config_from_dict(Settings.load_settings()).model
    phi = collect(range(0,2pi;length=9))[1:end-1]
    x = [-1., 1.]
    # Constant torsional amplitudes interpolate exactly between Fourier DVR nodes.
    vecs = zeros(32,2)
    vecs[1:8,1] .= 1/sqrt(8)
    vecs[25:32,2] .= 1/sqrt(8)
    sheets = Readout.tuning_vectors(x,phi,vecs,Readout.ci_angle(model))
    @test Readout.slice_kernel(sheets, [1. 0; 0 0]) ≈ [1. 0; 0 0]/(2pi)
    @test Readout.slice_kernel(sheets, [.75 .1im; -.1im .25]) ≈ [.75 0; 0 .25]/(2pi)
    @test_throws ErrorException Readout.slice_kernel(sheets, zeros(2,2))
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

@testset "Full-state torsion at x = 0" begin
    @test Readout.fourier_weight.(-3:3) ≈ [-2/(3pi), 0, 2/pi, 1, 2/pi, 0, -2/(3pi)]
    phi = (0:7) .* (2pi/8)
    # Orthogonal electronic sheets with momenta +1 and -2.
    V = zeros(ComplexF64,32,2)
    V[1:8,1] = cis.(phi)/sqrt(8)
    V[17:24,2] = cis.(-2phi)/sqrt(8)
    w = Readout.wigner_readout([0.,1.],phi,V,nothing,[1],[:torsion])
    Readout.record_wigner!(w,[.25 .1im; -.1im .75],1,nothing)
    angles, p, W = Readout.torsional_wigner(phi,w.data["torsion_kernel"])
    expected = .25 .* (p .== 1) .+ .75 .* (p .== -2)
    @test angles == -90:0.5:269.5
    @test maximum(abs, 2pi .* W[:,:,1] .- expected) < 1e-12
    # Adjacent rotor modes contribute at odd Fourier order, including a negative lobe.
    psi = (1 .+ im .* cis.(phi)) / 4
    a, k, W = Readout.torsional_wigner(phi, reshape(psi * psi',8,8,1))
    @test 2pi .* W[findfirst(==(2),k),:,1] ≈ (2/(3pi)) .* sind.(a)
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
        @test Set(keys(audit["operators"])) == Set(("MASH", "PSBR", "SBR"))
        @test Set(keys(expected)) == Set(("MASH_BR", "MASH_SBR", "BR_SBR"))
        @test actual["MASH_PSBR"] == expected["MASH_BR"]
        @test actual["PSBR_SBR"] == expected["BR_SBR"]
        @test actual["MASH_SBR"] == expected["MASH_SBR"]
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
    @testset "Small end-to-end FC and radiation figures" begin
        mktempdir() do out
            cmd = `$(Base.julia_cmd()) --project=$ROOT $ROOT/run.jl --figures 2,3,4,5,6,7,8,s1,s5,s6,s7 --trajectories 4000 --threads 2 --end-fs 8 --fc-snapshots 0,1,3,5 --rad-snapshots 1,2,5,8 --frame-spacing-fs 4 --output $out`
            @test success(cmd)
            for file in [["fig$n.pdf" for n in 2:8]; "s1.pdf"; "s5.pdf"; "s6.pdf"; "s7.pdf"]
                @test filesize(joinpath(out, "output/paper/figures", file)) > 1000
            end
            @test isfile(joinpath(out, "audit/environment.json"))
        end
    end
end

@testset "Continuous harmonic FC draws and operator normalisation" begin
    cfg = Settings.load_settings()
    m = Bath.MolecularBath(cfg)
    g = Launch.ground_widths(m)
    a = zeros(8,1,64)
    Collector.one_block(cfg,:fc,1.,0,[0],64,1,20260913,a)
    # Reproduce each FC trajectory’s continuous Gaussian draws from its seed.
    for id in axes(a,3)
        rng = Xoshiro(20260913+id)
        q,p = randn(rng)*sqrt(0.5),randn(rng)*sqrt(0.5)
        phi,pphi = randn(rng)*g.qphi,randn(rng)*g.pphi
        @test a[1:4,1,id] ≈ [q,phi,p,pphi]
    end
    grid=Readout.GridWigner([-1.,0.,1.],collect(-pi/2:pi/3:7pi/6);batch_q=2)
    V=zeros(36,1)
    V[[1,4],1].=inv(sqrt(2))
    reader=Readout.BinnedReadout(grid,V)
    @test eltype(reader.kernel)==ComplexF64
    @test eltype(reader.projected)==Float64
    weights=[1.,0.,1.,0.]
    frames(key)=Readout.CollectedFrame([Readout.CompactRecord(key,i-1,weights[i],0,0) for i in 1:4],weights)
    start=frames(0)
    raw=Readout.reconstruct!(reader,start)
    @test !iszero(norm(raw))
    padded = Readout.CollectedFrame(start.records, vcat(weights, zeros(4)))
    @test Readout.reconstruct!(reader,padded) ≈ raw/2
end

@testset "Direct slices use the full-state trace" begin
    cfg = Settings.config_from_dict(Settings.load_settings())
    b = Readout.DirectWigner(cfg,:rad,[0,25,50,100,200],[:cis,:ci,:torsion])
    centre = (q=[0.,2pi], p=zeros(2))
    outside = (q=[1.,1.], p=zeros(2))
    for t in b.frames
        Readout.bin_wigner!(b,centre,t,1.,1)
        Readout.bin_wigner!(b,outside,t,1.,1)
        Readout.bin_wigner!(b,centre,t,-.2,2)
    end
    z = Readout.wigner_payload([b],2)
    @test z["mash_trace"] ≈ fill(.9,5)
    @test all(iszero,z["ci"])
    @test vec(sum(z["cis"];dims=(1,2))) .* (b.bin_x*b.bin_p*b.dphi) ≈ fill(.8/1.8,5)
    @test vec(sum(z["torsion"];dims=(1,2))) .* (b.dx*b.dphi) ≈ fill(.8/1.8,5)
end

@testset "Wigner binning preserves the optical trajectories" begin
    cfg = Settings.load_settings()
    cfg["figures"]["rad_snapshots_fs"] = [1.,2.,4.,6.]
    saved = collect(0:6)
    bins = Readout.DirectWigner(Settings.config_from_dict(cfg),:rad,saved,[:ci,:cis,:torsion])
    a = zeros(12,7,64)
    z = similar(a)
    m1 = Collector.one_block(cfg,:rad,1.,6,saved,64,1,20260913,a)
    m2 = Collector.one_block(cfg,:rad,1.,6,saved,64,1,20260913,z;bins)
    @test isequal(m1,m2) && isequal(a,z)
end

@testset "Mannouch–Kelly adiabatic preparation" begin
    cfg=Settings.load_settings()
    for dp in (1.0,0.6)
        cfg["radiation"]["mash_delta_p"]=dp
        m=Bath.MolecularBath(cfg)
        t=Bath.MASH.Workspace(m)
        rng=Xoshiro(81)
        u=sqrt(1-dp^2)
        for _ in 1:64
            wp,wc=Launch.radiative_launch_mash!(t,m,rng)
            side=t.spin[3]>0 ? 1. : -1.
            # SI Eq. (S14) for nuclear and coherence observables, in the measure dOmega/(4pi).
            @test wp ≈ 2*(abs(t.spin[3])*(1-dp*side)+u*t.spin[1])
            @test wc ≈ 2*(1-dp*side)+3u*t.spin[1]
            dp==1 && side>0 && @test wp==0 && wc==0
            # The spin average recovers the prepared state in the trajectory's own adiabatic basis.
            total=zeros(4)
            for h in (-1,1), z in (-1,1), j in 0:3
                s=h*(1+z/sqrt(3))/2
                t.spin=(sqrt(1-s^2)*cospi(j/2),sqrt(1-s^2)*sinpi(j/2),s)
                total .+= Bath.MASH.formal_components(t,Bath.MASH.initial_weights(t.spin,Launch.radiative_bloch(m))...)./16
            end
            b=Bath.MASH.diab_to_ad((2total[3],-2total[4],total[1]-total[2]),t.diabatic_half_gap,t.diabatic_coupling)
            @test total[1]+total[2] ≈ 1
            @test collect(b) ≈ [u,0.,-dp] atol=1e-12
        end
    end
    cfg["radiation"]["mash_delta_p"]=1.1
    @test_throws ErrorException Bath.MolecularBath(cfg)
end

@testset "Weak CI amplitude and full propagated signal" begin
    sheets = [[1.0 1.0], zeros(1,2)]
    c = normalize(ComplexF64[1, -1+1e-11])
    launch = (; c, rho=c*c')
    expected = abs2(sum(c))/real(tr(launch.rho))
    @test expected > 0
    @test real(Readout.slice_kernel(sheets,launch.rho; launch)[1]) ≈ expected rtol=1e-14
    # A second component must survive the same evaluation even when the initial tail is tiny.
    mixed = 0.6launch.rho + 0.2I
    @test real(Readout.slice_kernel(sheets,mixed; launch)[1]) ≈ 0.4
    signed = ComplexF64[0.6 im; -im 0.4]
    @test Readout.slice_kernel(sheets,signed)[1] ≈ 1.0
end
