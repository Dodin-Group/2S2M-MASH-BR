# Keep coordinates, momenta and electronic weights at the requested Wigner times using the operator
# readout's compact bin convention.
function wigner_branches(kind, modes)
    kind == :fc && return (:fc,)
    modes.tuning || return (:gain,)
    modes.torsion ? (:dark, :response, :gain) : (:dark, :response)
end

function wigner_batch!(dir, config, kind, modes, times, frames, firstid, batch, seed, dt, a, gain_traces, lock_io)
    for branch in wigner_branches(kind, modes)
        sample = if branch == :dark
            buf = Array{Float64}(undef, 8, length(times), batch)
            # Start from the same initial conditions as the illuminated trajectories.
            # Propagate the molecule and phonons with the light switched off to the last Figure 8 snapshot.
            steps = round.(Int, times ./ dt)
            one_block(config, :fc, dt, last(steps), steps, batch, firstid, seed, buf; launch_kind = :rad)
            buf
        else
            a[:, frames, :]
        end
        if branch == :response
            # The paired branches occupy the same nuclear phase-space point; subtract optical loss
            # from gain there.
            sample[5:8,:,:] .-= view(sample,9:12,:,:)
        end
        # Gain uses the same final live trace as the retained operator history.
        traces = if branch == :gain
            gain_traces
        else
            k = kind == :fc ? 1 : length(times)
            weights = sample[5,k,:] + sample[6,k,:]
            weights[isnan.(sample[1,end,:])] .= 0
            weights
        end
        all(isfinite, traces) || error("Nonfinite Wigner trajectory trace")
        folder = joinpath(dir, string(branch))
        lock(lock_io) do
            mkpath(folder)
            path = joinpath(folder, "trace_weights.bin")
            open(path, isfile(path) ? "r+" : "w+") do io
                seek(io, 8(firstid-1))
                write(io, traces)
            end
        end
        for (i,t) in enumerate(times)
            records = compact_records(sample, firstid, i, config)
            lock(lock_io) do
                open(io -> write(io, records), joinpath(folder,"$t.bin"), "a")
            end
        end
    end
end

"""Use the full FC state for both views. Radiation uses dark plus response in Fig. 8 and gain in Fig. 9."""
function finish_wigner(dir, config, kind, modes, times, ntraj, path, initial)
    basis = npzread(joinpath(RUN, "output/paper/basis/dynamics.npz"), ["x", "phi", "vecs"])
    x, phi = vec(basis["x"]), vec(basis["phi"])
    vectors = basis["vecs"]
    reader = BinnedReadout(GridWigner(x, phi), vectors)
    w = Readout.wigner_readout(x, phi, vectors, config_from_dict(config), kind, times, modes)
    control = Readout.launch_control(reader, initial, basis, config, kind)
    for (i, t) in enumerate(times)
        rho = zeros(ComplexF64, size(vectors, 2), size(vectors, 2))
        for branch in wigner_branches(kind, modes)
            input = joinpath(dir, string(branch), "$t.bin")
            valid = filesize(input) ÷ sizeof(CompactRecord)
            valid == 0 && branch == :response && continue
            valid > 0 || error("No $branch trajectories at $t fs")
            # Keep a common launch denominator even before every optical insertion has occurred.
            op = with_frame(input, ntraj, valid) do frame
                reconstruct_controlled!(reader, frame, control)
            end
            if branch == :gain
                Readout.record_torsion!(w, op, i)
            else
                rho .+= op
            end
        end
        modes.tuning && (w.data["wigner_kernel"][:,:,i] = ci_kernel(w.sheets, rho))
        kind == :fc && modes.torsion && Readout.record_torsion!(w, rho, i)
    end
    w.data["x_grid"] = x
    npzwrite(path * ".tmp.npz", w.data)
    mv(path * ".tmp.npz", path; force = true)
end
