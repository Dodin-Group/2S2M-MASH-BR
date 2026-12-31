# Both methods use these same slices and times. The supplement adds the FC endpoint
# at cis and the unilluminated frame to both radiation slices.
const WIGNER_VIEWS = Dict(
    "fig4" => ("fc", :ci), "fig5" => ("fc", :torsion), "fig7" => ("rad", :torsion),
    "s5" => ("fc", :cis), "s6" => ("rad", :cis), "s7" => ("rad", :ci),
)

function wigner_views(kind)
    names = split(get(ENV, "MASH_BR_WIGNER_" * uppercase(string(kind)), ""), ','; keepempty=false)
    Symbol.(names)
end

function wigner_times(kind, snapshots, finish, views)
    times = copy(snapshots)
    if kind == :fc && :cis in views
        push!(times, finish)
    elseif kind == :rad && (:cis in views || :ci in views)
        pushfirst!(times, 0)
    end
    unique(times)
end

ci_angle(model) = 2pi - acos(1 - 2(model.E1-model.E0)/(model.W0+model.W1))

"""Direct signed nuclear bins. The final dimension separates background and optical response."""
struct DirectWigner
    frames::Vector{Int}
    times::Vector{Int}
    dx::Float64
    dphi::Float64
    xmin::Float64
    bin_x::Float64
    bin_p::Float64
    angle::Float64
    traces::Matrix{Float64}
    fields::Dict{Symbol,Array{Float64,4}}
end

function DirectWigner(config, kind, saved, views)
    g = config.grid
    finish = kind == :fc ? config.dynamics.fc_end_fs : config.dynamics.rad_end_fs
    snapshots = getproperty(config.figures, Symbol(kind, "_snapshots_fs"))
    times = Int.(wigner_times(kind, snapshots, finish, views))
    frames = [something(findfirst(==(t), times), 0) for t in saved]
    n = 2g.nx
    dx = (g.x_hi-g.x_lo)/(g.nx-1)
    traces = zeros(length(times), kind == :fc ? 1 : 2)
    fields = Dict{Symbol,Array{Float64,4}}()
    for view in views
        shape = view == :torsion ? (g.nphi+1, g.nphi) : (n,n)
        fields[view] = zeros(shape..., size(traces)...)
    end
    DirectWigner(frames, times, dx, 2pi/g.nphi, g.x_lo, (g.x_hi-g.x_lo)/n,
                 2pi/(dx*n), :ci in views ? ci_angle(config.model) : 0.0, traces, fields)
end

"""Accumulate the electronic trace, integrating over the unobserved momentum."""
@inline function bin_wigner!(bins, traj, t, weight, branch)
    bins.traces[t,branch] += weight
    x, phi = traj.q[1], traj.q[2]
    for (view, field) in bins.fields
        if view == :torsion
            -bins.dx/2 <= x < bins.dx/2 || continue
            # Unit momentum bins centred on integer p_phi; angular cells start at -π/2.
            i = floor(Int, traj.p[2] + size(field,1)/2) + 1
            j = floor(Int, size(field,2)*mod(phi/(2pi)+0.25, 1.0)) + 1
        else
            centre = view == :cis ? 0.0 : bins.angle
            delta = rem2pi(phi-centre, RoundNearest)
            -bins.dphi/2 <= delta < bins.dphi/2 || continue
            i = floor(Int, (x-bins.xmin)/bins.bin_x) + 1
            j = floor(Int, (traj.p[1]+pi/bins.dx)/bins.bin_p) + 1
        end
        if 1 <= i <= size(field,1) && 1 <= j <= size(field,2)
            field[i,j,t,branch] += weight
        end
    end
end

function wigner_payload(workers, ntraj)
    bins = first(workers)
    traces = sum(w.traces for w in workers)
    trace = vec(sum(traces; dims=2))
    all(isfinite, trace) && all(>(0), trace) || error("Invalid full-state trace")
    data = Dict{String,Any}("wigner_times_fs"=>bins.times, "mash_trace"=>trace/ntraj,
                            "mash_ntraj"=>[ntraj])
    for view in keys(bins.fields)
        sums = sum(w.fields[view] for w in workers)
        if view == :torsion
            n = size(sums,2)
            data["mash_phi_deg"] = -90 .+ ((0:n-1) .+ 0.5) .* (360/n)
            data["mash_x_width"] = [bins.dx]
            volume = bins.dx * bins.dphi
        else
            n = size(sums,1)
            data["mash_x_edges"] = bins.xmin .+ (0:n) .* bins.bin_x
            data["mash_px_edges"] = (-n÷2:n÷2) .* bins.bin_p
            data["mash_phi_width_rad"] = [bins.dphi]
            volume = bins.bin_x * bins.bin_p * bins.dphi
        end
        # Add the signed gain-minus-loss term before dividing by the global trace.
        full = dropdims(sum(sums; dims=4); dims=4)
        data[string(view)] = full ./ reshape(volume .* trace, 1,1,:)
    end
    data
end
