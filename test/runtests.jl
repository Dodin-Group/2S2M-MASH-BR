using Test, MashBR, LinearAlgebra, Random, TOML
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
    @test PaperWorkflow.parse_options(String[]).figures == collect(2:10)
    for mask = 1:511  # All nonempty selections of Figures 2–10.
        figures = [n for n = 2:10 if mask & (1 << (n-2)) != 0]
        p = PaperWorkflow.make_plan(settings, figures, tempdir())
        @test length(p.stages) == length(unique(s.name for s in p.stages))
        @test ("structure" in keys(p.signatures)) == (2 in figures)
        @test ("fc_mash" in keys(p.signatures)) == any(in(figures), (3, 4, 5, 10))
        @test ("rad_mash" in keys(p.signatures)) == any(in(figures), (7, 8, 9, 10))
        @test p.operators == (10 in figures)
    end
    single = PaperWorkflow.make_plan(settings, [3], tempdir())
    full = PaperWorkflow.make_plan(settings, collect(2:10), tempdir())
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
            "6",
        ])
    end
    for (fig, kind) in [(4, "fc"), (5, "fc"), (8, "rad")]
        options = PaperWorkflow.parse_options(["--figure",string(fig),"--snapshots","0,1,2,3"])
        @test options.settings["figures"][kind*"_snapshots_fs"] == [0,1,2,3]
    end
    for args in (["--figure", "11"], ["--figure", "9", "--snapshots", "0,1,2,3"],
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

@testset "Figure 6 preparation and source operators" begin
    result = Readout.compute_figure6_operators(joinpath(ROOT, "readout/data/figure6_reference.npz"))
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

@testset "Torsion at x = 0 and optical conditioning" begin
    @test Readout.fourier_weight.(-3:3) ≈ [-2/(3pi), 0, 2/pi, 1, 2/pi, 0, -2/(3pi)]
    phi = (0:7) .* (2pi/8)
    # Orthogonal electronic sheets with momenta +1 and -2, with g at index 2.
    V = zeros(ComplexF64,32,2)
    V[1:8,1] = cis.(phi)/sqrt(8)
    V[17:24,2] = cis.(-2phi)/sqrt(8)
    config = (radiation=(ground_index=2,),)
    modes = (tuning=false, torsion=true)
    for kind in (:fc, :rad)
        w = Readout.wigner_readout([0.,1.],phi,V,config,kind,[1],modes)
        Readout.record_torsion!(w,[.25 .1im; -.1im .75],1)
        angles, p, W = Readout.torsional_wigner(phi,w.data["torsion_kernel"])
        expected = kind == :fc ? .25 .* (p .== 1) .+ .75 .* (p .== -2) : Float64.(p .== 1)
        @test angles == -90:0.5:269.5
        @test maximum(abs, 2pi .* W[:,:,1] .- expected) < 1e-12
    end
    # Adjacent rotor modes contribute at odd Fourier order, including a negative lobe.
    psi = (1 .+ im .* cis.(phi)) / 4
    a, k, W = Readout.torsional_wigner(phi, reshape(psi * psi',8,8,1))
    @test 2pi .* W[findfirst(==(2),k),:,1] ≈ (2/(3pi)) .* sind.(a)
    @test Collector.wigner_branches(:rad,modes) == (:gain,)
    @test Collector.wigner_branches(:rad,(tuning=true,torsion=true)) == (:dark,:response,:gain)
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
            cmd = `$(Base.julia_cmd()) --project=$ROOT $ROOT/run.jl --figures 3,4,5,6,7,8,9 --trajectories 4000 --threads 2 --end-fs 20 --fc-snapshots 0,5,12,20 --rad-snapshots 5,10,15,20 --output $out`
            @test success(cmd)
            for file in ("fig$n.pdf" for n in 3:9)
                @test filesize(joinpath(out, "output/paper/figures", file)) > 1000
            end
            @test isfile(joinpath(out, "audit/environment.json"))
        end
    end
end

@testset "Continuous harmonic FC draws and shared operator control" begin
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
    controls=map((2,0)) do firstid
        (; Y=raw,P=2raw,pilot=Readout.launch_contrast(start,firstid,2),firstid)
    end
    @test Readout.reconstruct_controlled!(reader,start,controls) ≈ 2raw
    @test Readout.reconstruct_controlled!(reader,frames(1),controls) ≈ Readout.reconstruct!(reader,frames(1))
end

@testset "Launch control leaves MASH trajectories and gain/loss untouched" begin
    cfg=Settings.load_settings()
    for kind in (:fc,:rad)
        n=64
        X=zeros(kind==:fc ? 8 : 12,7,n)
        Z=similar(X)
        init=zeros(8,n)
        m1=Collector.one_block(cfg,kind,1.,6,collect(0:6),n,1,20260913,X)
        m2=Collector.one_block(cfg,kind,1.,6,collect(0:6),n,1,20260913,Z;initial=init)
        @test isequal(m1,m2) && isequal(X,Z)
        dark=zeros(8,1,n)
        Collector.one_block(cfg,:fc,1.,0,[0],n,1,20260913,dark;launch_kind=kind)
        @test init==dark[:,1,:]
    end
end

@testset "Mannouch–Kelly adiabatic preparation" begin
    cfg=Settings.load_settings()
    for dp in (1.0,0.6)
        cfg["radiation"]["mash_delta_p"]=dp
        m=Bath.MolecularBath(cfg)
        for q in ((0.,0.),(-1.,0.1),(1.,1.7))
            k,d=TwoStateTwoMode.molecular_terms(m,q)
            b=Launch.radiative_bloch(m,q)
            @test collect(Bath.MASH.diab_to_ad(b,k,d)) ≈ [sqrt(1-dp^2),0.,-dp]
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
    @test real(Readout.ci_kernel(sheets,launch.rho; launch)[1]) ≈ expected rtol=1e-14
    # A second component must survive the same evaluation even when the initial tail is tiny.
    mixed = 0.6launch.rho + 0.2I
    @test real(Readout.ci_kernel(sheets,mixed; launch)[1]) ≈ 0.4
    signed = ComplexF64[0.6 im; -im 0.4]
    @test Readout.ci_kernel(sheets,signed)[1] ≈ 1.0
end

@testset "Shared launch control from physical FC and radiation draws" begin
    # Small, even phi grid without reflection-fixed nodes.
    cfg=Settings.load_settings()
    grid=cfg["grid"]
    grid["nx"],grid["nphi"],grid["x_lo"],grid["x_hi"]=3,6,-1.,1.
    x=[-1.,0.,1.]
    phi=collect(-pi/2:pi/3:7pi/6)
    V=zeros(36,2)
    V[[7,10],1].=inv(sqrt(2))
    V[[25,28],2].=inv(sqrt(2))
    b=Dict("x"=>x,"phi"=>phi,"vecs"=>V)
    rd=Readout.BinnedReadout(Readout.GridWigner(x,phi;batch_q=2),V)
    for (kind,dp) in ((:fc,1.),(:rad,1.),(:rad,0.6))
        cfg["radiation"]["mash_delta_p"]=dp
        z=zeros(8,128)
        a=zeros(8,2,128)
        Collector.one_block(cfg,:fc,1.,1,[0,1],128,1,20260913,a;launch_kind=kind,initial=z)
        ctrl=Readout.launch_control(rd,z,b,cfg,kind)
        for i in 1:2
            r=Readout.compact_records(a,1,i,cfg)
            f=Readout.CollectedFrame(collect(reinterpret(Readout.CompactRecord,r)),a[5,1,:]+a[6,1,:])
            got=Readout.reconstruct_controlled!(rd,f,ctrl)
            @test ishermitian(got) && all(isfinite,got)
            if i==1
                @test all(c->Readout.launch_slope(f,c)≈1.,ctrl)
                @test got ≈ (ctrl[1].P+ctrl[2].P)/2 atol=1e-13
            end
        end
    end
end
