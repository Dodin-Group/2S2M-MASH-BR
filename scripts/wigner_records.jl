# Keep coordinates, momenta and electronic weights at the requested Wigner times using the operator
# readout's compact bin convention.
function wigner_batch!(dir, config, kind, times, frames, firstid, batch, seed, dt, a, lock_io)
    group = kind == :fc ? 1 : 1 + iseven((firstid-1)÷batch + 1)
    branches = kind == :fc ? (:fc,) : (:dark, :response)
    for branch in branches
        sample = if branch == :dark
            buf = Array{Float64}(undef, 8, length(times), batch)
            # Start from the same ground-state initial conditions as the illuminated trajectories.
            # Propagate the molecule and phonons with the light switched off to the last Figure 7 snapshot.
            one_block(config, :fc, dt, last(times), times, batch, firstid, seed, buf; launch_kind=:rad)
            buf
        else
            copy(a[:,frames,:])
        end
        if branch == :response
            # The paired branches occupy the same nuclear phase-space point; subtract optical loss
            # from gain there.
            sample[5:8,:,:] .-= view(sample,9:12,:,:)
        end
        traces = sample[5,end,:] + sample[6,end,:]
        traces[isnan.(sample[1,end,:])] .= 0
        all(isfinite, traces) || error("Nonfinite Wigner trajectory trace")
        folder = joinpath(dir, "$(branch)_$group")
        lock(lock_io) do
            mkpath(folder)
            open(joinpath(folder, "trace_weights.bin"), isfile(joinpath(folder,"trace_weights.bin")) ? "r+" : "w+") do io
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

function finish_wigner(dir, config, kind, times, ntraj, path)
    basis=npzread(joinpath(RUN,"output/paper/basis/dynamics.npz"), ["x","phi","vecs"])
    x, phi = vec(basis["x"]), vec(basis["phi"])
    reader=BinnedReadout(GridWigner(x,phi),basis["vecs"])
    sheets=ci_vectors(x, phi, basis["vecs"], config_from_dict(config).model)
    kernels=zeros(ComplexF64,length(x),length(x),length(times))
    for (i,t) in enumerate(times)
        rho=zeros(ComplexF64,size(basis["vecs"],2),size(basis["vecs"],2))
        for folder in sort(readdir(dir; join=true))
            input=joinpath(folder,"$t.bin")
            valid=filesize(input)÷sizeof(CompactRecord)
            valid==0 && continue
            # Restore the common launch denominator before combining dark and signed response. The
            # trace normalisation belongs to the combined illuminated operator.
            tracefile=joinpath(folder,"trace_weights.bin")
            local_n=filesize(tracefile)÷sizeof(Float64)
            with_frame(input,local_n,valid) do frame
                rho .+= (valid/ntraj) .* reconstruct!(reader,frame)
            end
        end
        kernels[:,:,i] = ci_kernel(sheets,rho)
    end
    npzwrite(path*".tmp.npz",Dict("wigner_kernel"=>kernels,"wigner_times_fs"=>times,"x_grid"=>x))
    mv(path*".tmp.npz",path;force=true)
end
