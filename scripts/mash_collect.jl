using Random, LinearAlgebra, TOML, NPZ
using MashBR.Readout
using MashBR: TwoStateTwoMode, Bath, Launch
using MashBR.Settings, .Bath, .Bath.MASH, .Bath.EventIntegrator, .Launch
BLAS.set_num_threads(1)
const BASE=dirname(@__DIR__)
const RUN=get(ENV, "MASH_BR_RUN_ROOT", BASE)

# Sample the optical insertion uniformly over all midpoint intervals of the configured
# radiation exposure, even when the last requested snapshot is earlier.
source_bin(rng, nsteps) = min(floor(Int, nsteps*rand(rng)), nsteps-1)

"""
Add one trajectory's signed electronic moments at `frame` and gain/loss `stage`.
Mutates `stats`: seven first/second moments plus the cis-S0/trans-S1 cross moment
needed for the ratio-estimator uncertainty. `traj` and `components` are unchanged.
"""
function accumulate!(stats, frame, traj, components, stage)
    r00, r11, re01, im01=components
    phi=mod(traj.q[2]+pi/2, 2pi)-pi/2
    cis=abs(mod(phi+pi, 2pi)-pi)<pi/2
    values=(r00, r11, cis ? r00 : 0.0, cis ? 0.0 : r11, r00+r11, re01, im01)
    @inbounds for k = 1:7
        stats[k, frame, stage, 1]+=values[k]
        stats[k, frame, stage, 2]+=values[k]^2
    end
    # Include the covariance between cis-S0 and trans-S1 in the uncertainty of their population ratio.
    stats[8, frame, stage, 1]+=values[3]*values[4]
end

"""
Propagate `count` trajectories beginning at ID `first` and return yield-moment sums.
`dt_fs` is the outer step in fs. `saved` contains integer step indices. Each
trajectory owns an RNG seeded by seed + ID. `archive[:,frame,trajectory]` is filled
with (x,phi,px,pphi,rho00,rho11,Re01,Im01), plus four loss components for :rad.
Before radiation insertion the archive contains NaN sentinels. All stored weights
are unnormalised ensemble contributions, not per-trajectory density operators.
"""
function one_block(config, kind, dt_fs, nsteps, saved, count, first, seed, archive; bins=nothing)
    model=MolecularBath(config)
    traj=Workspace(model)
    dt=dt_fs/HBAR_EV_FS
    stepper=EventStepper(model, dt)
    halfstepper=kind==:rad ? EventStepper(model, dt/2) : nothing
    # The radiation Wigner panels also need the same trajectory without light.
    dark = kind == :rad && bins !== nothing ? Workspace(model) : nothing
    nf=length(saved)
    stages=kind==:fc ? 1 : 2
    stats=zeros(8, nf, stages, 2)
    horizon=nsteps*dt_fs
    for trajectory = first:(first+count-1)
        local_trajectory=trajectory-first+1
        rng=Xoshiro(seed+trajectory)
        w_pop, w_coh=sample_launch!(traj, model, rng, kind)
        # At ΔP=1 the upper hemisphere contributes exactly zero to every branch.
        if iszero(w_pop) && iszero(w_coh)
            archive[:,:,local_trajectory] .= NaN
            continue
        end
        dark_weight = w_pop
        event=kind==:fc ? -1 : source_bin(rng, nsteps)
        live=kind==:fc
        source_weight=1.0
        loss_w_pop=0.0
        loss_w_coh=0.0
        frame=1
        for step = 0:nsteps
            if frame<=nf && step==saved[frame]
                if bins !== nothing && bins.frames[frame] != 0
                    t = bins.frames[frame]
                    background = kind == :rad && live ? dark : traj
                    Readout.bin_wigner!(bins, background, t, dark_weight, 1)
                    if kind == :rad && live
                        response = source_weight * (w_pop - loss_w_pop)
                        Readout.bin_wigner!(bins, traj, t, response, 2)
                    end
                end
                if live
                    gain=source_weight .* formal_components(traj, w_pop, w_coh)
                    accumulate!(stats, frame, traj, gain, 1)
                    archive[1:4, frame, local_trajectory].=(
                        traj.q[1],
                        mod(traj.q[2]+pi/2, 2pi)-pi/2,
                        traj.p[1],
                        traj.p[2],
                    )
                    archive[5:8, frame, local_trajectory].=gain
                    if kind==:rad
                        loss=source_weight .* formal_components(traj, loss_w_pop, loss_w_coh)
                        accumulate!(stats, frame, traj, loss, 2)
                        archive[9:12, frame, local_trajectory].=loss
                    end
                else
                    archive[:, frame, local_trajectory].=NaN
                end
                frame+=1
            end
            step==nsteps && break
            if dark !== nothing && step >= event && step < last(bins.times)
                if step == event
                    copyto!(dark.q, traj.q)
                    copyto!(dark.p, traj.p)
                    dark.spin = traj.spin
                    MASH.refresh!(dark, model)
                end
                event_step!(dark, model, stepper)
            end
            if kind==:rad && step==event
                # Insert the weak optical source at the selected midpoint. Gain and loss share one new
                # full-sphere spin and keep the incoming nuclear coordinates and momenta. Sampling the
                # time integrates the stationary source.
                event_step!(traj, model, halfstepper)
                source_weight=radiation_rate(model, traj.q)*horizon
                newspin=sample_spin(rng)
                w_pop, w_coh, loss_w_pop, loss_w_coh=source_weights(
                    traj,
                    model,
                    w_pop,
                    w_coh,
                    newspin,
                )
                traj.spin=newspin
                MASH.refresh!(traj, model)
                live=true
                event_step!(traj, model, halfstepper)
            else
                event_step!(traj, model, stepper)
            end
        end
    end
    stats
end

"""Write an array's native bytes and rename only after the complete write succeeds."""
function write_array(path, value)
    open(io -> write(io, value), path * ".tmp", "w")
    mv(path * ".tmp", path; force = true)
end

"""Commit TOML metadata without exposing a partially written final file."""
function write_toml(path, value)
    open(io -> TOML.print(io, value), path * ".tmp", "w")
    mv(path * ".tmp", path; force = true)
end

"""
Bin selected archive frames into raw (00,11,Re01,Im01) coordinate sums.
Returns a 4 x Nx x Nphi x Nframe array, before division by trajectory count and
cell area. Figure 6 uses gain minus loss for the response.
"""
function compact_snapshots(
    a::Array{Float64,3},
    snapshot_indices::Vector{Int},
    radiative::Bool,
    x0::Float64,
    phi0::Float64,
    dx::Float64,
    dphi::Float64,
    nx::Int,
    nphi::Int,
)
    histogram=zeros(4, nx, nphi, length(snapshot_indices))
    @inbounds for (i, f) in enumerate(snapshot_indices), j in axes(a, 3)
        # Skip pre-insertion paths when histogramming the signed radiation response.
        isnan(a[1, f, j]) && continue
        ix=floor(Int, (a[1, f, j]-(x0-dx/2))/dx)+1
        ip=mod(floor(Int, (a[2, f, j]-phi0)/dphi+0.5), nphi)+1
        if 1<=ix<=nx
            for k = 1:4
                histogram[k, ix, ip, i]+=a[k+4, f, j]-(radiative ? a[k+8, f, j] : 0.0)
            end
        end
    end
    histogram
end


"""
Propagate :fc or :rad in parallel 2000-trajectory batches using settings.toml.
`ntraj` is a multiple of 2000 with at least two batches (for the standard error).
Each trajectory has seed 20260913 + its one-based ID, independent of scheduling.
Write densities, errors, yield moments and direct Wigner bins to output/mash.
Only Figure 8 needs temporary trajectory records.
"""
function collect_case(kind::Symbol, ntraj::Int)
    config = load_settings()
    grid, dynamics, figures = config["grid"], config["dynamics"], config["figures"]
    dt = Float64(dynamics["time_step_fs"])
    seed = 20260913
    batch = 2000
    finish=Int(dynamics[string(kind)*"_end_fs"])
    snapshots=unique(vcat(figures[string(kind)*"_snapshots_fs"], finish))
    spacing=Int(dynamics["frame_spacing_fs"])
    views = Readout.wigner_views(kind)
    record_operators=get(ENV, "MASH_BR_OPERATORS", "1")=="1"
    regular=Int.(saved_times(finish, spacing))
    times=sort(unique(vcat(regular, Int.(snapshots))))
    nsteps = round(Int, finish/dt)
    saved = round.(Int, times ./ dt)
    snapshot_indices = Int[findfirst(==(t), times) for t in snapshots]
    ftimes=record_operators ? (kind==:fc ? regular : regular[2:end]) : Int[]
    fi=Int[findfirst(==(t), times) for t in ftimes]
    path=joinpath(RUN, "output/mash", string(kind))
    temp=joinpath(RUN, "output/temporary", string(kind))
    mkpath(path)
    record_operators && mkpath(temp)
    files=[joinpath(temp, "frame_$(t).bin") for t in ftimes]
    frame_streams=[open(file, "w") for file in files]
    frame_locks=[ReentrantLock() for _ in ftimes]
    contract=Dict(
        "case"=>string(kind),
        "ntraj"=>ntraj,
        "batch_size"=>batch,
        "seed"=>seed,
        "dt_fs"=>dt,
        "end_fs"=>finish,
        "times_fs"=>times,
        "snapshot_times_fs"=>snapshots,
        "operator_times_fs"=>ftimes,
        "settings"=>config,
        "estimator"=>"two-state MASH preparation-weighted population and coherence estimators; uniform auxiliary spins",
        "integration"=>"crossing-resolved symmetric Cayley splitting",
        "julia_threads"=>Threads.nthreads(),
        "BLAS_threads"=>1,
        "compact_storage"=>"32-byte little-endian records: key UInt32, trajectory ID UInt32, rho00/Re01/Im01 Float64; invariant traces in separate file",
        "compact_normalization"=>"Unnormalised electronic weights; coordinate histograms use Ntotal; operator contributions use Ntotal before trace normalisation",
        "record_operators"=>record_operators,
        "temporary_path"=>relpath(temp, RUN),
    )
    if kind == :rad
        contract["radiative_density"] = "midpoint insertion, gain minus loss"
        contract["optical_gain_readout"] = "Figure 8(b) uses gain on the excited block"
    end
    write_toml(joinpath(path, "contract.toml"), contract)
    nb=ntraj÷batch
    ns=kind==:fc ? 1 : 2
    nx, nphi=Int(grid["nx"]), Int(grid["nphi"])
    histogram_sum=zeros(4, nx, nphi, length(snapshot_indices))
    histogram_sumsq=zeros(size(histogram_sum))
    stats=zeros(8, length(times), ns, 2)
    tracew=record_operators ? zeros(ntraj) : Float64[]
    record_counts=zeros(Int, length(ftimes))
    lk=ReentrantLock()
    completed=0
    x0, phi0 = grid["x_lo"], grid["phi_lo"]
    dx = (grid["x_hi"]-x0)/(nx-1)
    dphi=2pi/nphi
    workers = min(Threads.nthreads(), nb)
    cfg = config_from_dict(config)
    bins = isempty(views) ? nothing :
        [Readout.DirectWigner(cfg, kind, times, views) for _ in 1:workers]
    started=time()
    try
        # Propagate trajectories independently within each batch and lock only shared output records
        # and ensemble sums.
        Threads.@threads for worker in 1:workers
            a=Array{Float64}(undef, kind==:fc ? 8 : 12, length(times), batch)
            local_bins = isnothing(bins) ? nothing : bins[worker]
            for b in worker:workers:nb
                first=(b-1)*batch+1
                s=one_block(config, kind, dt, nsteps, saved, batch, first, seed, a; bins=local_bins)
                h=compact_snapshots(a, snapshot_indices, kind==:rad, x0, phi0, dx, dphi, nx, nphi)
                k=kind==:fc ? 1 : length(times)
                tw = [isnan(a[1,k,j]) ? 0.0 : a[5,k,j]+a[6,k,j] for j in 1:batch]
                # Check the final live electronic weights and accumulated observables for nonfinite values
                # before adding a batch.
                all(isfinite, tw) && all(isfinite, s) && all(isfinite, h) || error("Nonfinite output")
                record_operators && (tracew[first:(first+batch-1)].=tw)
                for (i, f) in enumerate(fi)
                    # Figure 8(b) uses the MASH optical gain for its normalised excited-block comparison.
                    buffer=compact_records(a, first, f, config)
                    Base.lock(frame_locks[i]) do
                        write(frame_streams[i], buffer)
                        record_counts[i]+=length(buffer)÷4
                    end
                end
                Base.lock(lk) do
                    histogram_sum.+=h
                    histogram_sumsq.+=h .^ 2
                    stats.+=s
                    completed+=1
                    if completed%100==0 || completed==nb
                        println(
                            kind,
                            " ",
                            completed,
                            "/",
                            nb,
                            " batches; ",
                            round(time()-started; digits = 1),
                            " s",
                        )
                        flush(stdout)
                    end
                end
            end
        end
        foreach(close, frame_streams)
        record_operators && write_array(joinpath(temp, "trace_weights.bin"), tracew)
        area=dx*dphi
        density=histogram_sum ./ (ntraj*area)
        # Remove negative roundoff in the batch variance before taking the sampling standard error.
        se=sqrt.(
            max.(0.0, (histogram_sumsq .- histogram_sum .^ 2 ./ nb) ./ (nb*(nb-1)*batch^2*area^2)),
        )
        write_array(joinpath(path, "density.bin"), density)
        write_array(joinpath(path, "density_se.bin"), se)
        write_array(joinpath(path, "stats.bin"), stats)
        result=Dict(
            "ntraj"=>ntraj,
            "wall_compute_s"=>time()-started,
            "density_shape"=>collect(size(density)),
            "stats_shape"=>collect(size(stats)),
            "record_counts"=>record_counts,
            "temporary_bytes"=>sum(filesize, files; init = 0)+8length(tracew),
        )
        if bins !== nothing
            file = joinpath(path, "wigner.npz")
            npzwrite(file*".tmp.npz", Readout.wigner_payload(bins, ntraj))
            mv(file*".tmp.npz", file; force=true)
        end
        write_toml(joinpath(path, "result.toml"), result)
        println("COMPLETE ", kind, " ", round(result["wall_compute_s"]; digits = 2), " s")
    finally
        foreach(io->isopen(io) && close(io), frame_streams)
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    trajectories = length(ARGS)>1 ? parse(Int, ARGS[2]) : load_settings()["run"]["trajectories"]
    collect_case(Symbol(ARGS[1]), trajectories)
end
