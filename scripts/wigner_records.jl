# Keep coordinates, momenta and electronic weights at the requested Wigner times using the operator
# readout's compact bin convention.
wigner_branches(kind) = kind == :fc ? (:fc,) : (:dark, :response)

function wigner_batch!(dir, config, kind, times, frames, firstid, batch, seed, dt, a, lock_io)
    for branch in wigner_branches(kind)
        sample = if branch == :dark
            buf = Array{Float64}(undef, 8, length(times), batch)
            # Start from the same initial conditions as the illuminated trajectories.
            # Propagate the molecule and phonons with the light switched off to the last Figure 7 snapshot.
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
        k = kind == :fc ? 1 : length(times)
        traces = sample[5,k,:] + sample[6,k,:]
        traces[isnan.(sample[1,end,:])] .= 0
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

"""Normalise the full FC state or the phonon-only state plus the signed radiative response."""
function finish_wigner(dir, config, kind, times, ntraj, path, initial)
    basis = npzread(joinpath(RUN, "output/paper/basis/dynamics.npz"), ["x", "phi", "vecs"])
    x, phi = vec(basis["x"]), vec(basis["phi"])
    vectors = basis["vecs"]
    reader = BinnedReadout(GridWigner(x, phi), vectors)
    sheets = ci_vectors(x, phi, vectors, config_from_dict(config).model)
    kernels = zeros(ComplexF64, length(x), length(x), length(times))
    control = Readout.launch_control(reader, initial, basis, config, kind)
    for (i, t) in enumerate(times)
        rho = zeros(ComplexF64, size(vectors, 2), size(vectors, 2))
        for branch in wigner_branches(kind)
            input = joinpath(dir, string(branch), "$t.bin")
            valid = filesize(input) ÷ sizeof(CompactRecord)
            valid == 0 && continue
            # Keep a common launch denominator even before every optical insertion has occurred.
            with_frame(input, ntraj, valid) do frame
                rho .+= reconstruct_controlled!(reader, frame, control)
            end
        end
        kernels[:, :, i] = ci_kernel(sheets, rho)
    end
    data = Dict("wigner_kernel" => kernels, "wigner_times_fs" => times, "x_grid" => x)
    npzwrite(path * ".tmp.npz", data)
    mv(path * ".tmp.npz", path; force = true)
end
