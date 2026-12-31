"""Evaluate the two diabatic sheets at a fixed angle using the Fourier cardinal kernel."""
function tuning_vectors(x, phi, vectors, angle)
    n = length(phi)
    # Evaluate the off-grid torsion with the Fourier cardinal kernel, retaining the Nyquist term.
    weights = map(phi) do node
        d = angle - node
        (1 + 2sum(k -> cos(k*d), 1:n÷2-1) + cos(n÷2*d)) / (n*sqrt(2pi/n))
    end
    nx, nb = length(x), size(vectors, 2)
    sheets = reshape(transpose(weights) * reshape(vectors, n, :), nx, 2, nb)
    return [Matrix(sheets[:, a, :]) for a in 1:2]
end

function slice_kernel(sheets, rho; launch=nothing)
    # Evaluate both sides at the same fixed coordinate and trace out the two diabatic states.
    trace_rho = real(tr(rho))
    isfinite(trace_rho) && trace_rho > 0 || error("Cannot normalise the selected Wigner operator: trace = $trace_rho")
    # Evaluate the pure quantum launch from amplitudes before adding the propagated change.
    delta = isnothing(launch) ? rho : rho - launch.rho
    kernel = sum((v * delta) * v' for v in sheets)
    if !isnothing(launch)
        for v in sheets
            u = v * launch.c
            kernel .+= u * u'
        end
    end
    (kernel + kernel') / (2trace_rho)
end

"""Evaluate the forward sinc-DVR Wigner transform for a stack of tuning-coordinate kernels.
The result is ordered (x, pₓ, snapshot). The electronic trace and torsional-momentum
integral have already been taken in slice_kernel. Units use ħ = 1.
"""
function tuning_wigner(nodes, kernels, x, px)
    n = length(nodes)
    n >= 2 || throw(ArgumentError("The sinc grid needs at least two nodes"))
    dx = nodes[2] - nodes[1]
    dx > 0 && all(d -> isapprox(d, dx), diff(nodes)) || error("Expected a uniform ascending sinc grid")
    size(kernels)[1:2] == (n,n) || throw(DimensionMismatch("Kernel and sinc grid sizes disagree"))
    all(ishermitian, eachslice(kernels; dims=3)) || error("Expected Hermitian tuning kernels")
    nt = size(kernels, 3)
    midpoints = first(nodes) .+ (0:2n-2) .* (dx/2)
    weights = zeros(length(x), length(midpoints))
    grouped = zeros(length(midpoints), nt)
    field = zeros(length(x), length(px), nt)
    for (k,p) in enumerate(px)
        # Overlap of the two sinc momentum bands vanishes at and beyond |p| = π/dx.
        band = 2max(0., pi/dx - abs(p))
        iszero(band) && continue
        for (m,mid) in enumerate(midpoints), (a,q) in enumerate(x)
            weights[a,m] = dx * band / (2pi^2) * sinc(band*(q-mid)/pi)
        end
        # Pairs of DVR nodes with equal midpoint share the same spatial sinc factor.
        fill!(grouped, 0)
        for j in 1:n, i in 1:n
            phase = cis(-p*(nodes[i]-nodes[j]))
            for t in 1:nt
                grouped[i+j-1,t] += real(phase * kernels[i,j,t])
            end
        end
        mul!(view(field,:,k,:), weights, grouped)
    end
    field
end


"""Evaluate the tuning DVR at x = 0. The torsional kernel retains the full state."""
function torsion_vectors(x, phi, vectors)
    dx = x[2]-x[1]
    weights = sinc.(-x ./ dx) ./ sqrt(dx)
    v = reshape(vectors, length(phi),length(x),2,:)
    [dropdims(sum(v[:,:,a,:] .* weights'; dims=2); dims=2) for a in 1:2]
end

function wigner_readout(x, phi, vectors, model, times, views)
    sheets = Dict{Symbol,Vector{Matrix{eltype(vectors)}}}()
    data = Dict{String,Any}("wigner_times_fs"=>times)
    for view in views
        sheets[view] = view == :torsion ? torsion_vectors(x,phi,vectors) :
            tuning_vectors(x,phi,vectors,view == :cis ? 0.0 : ci_angle(model))
        n = size(first(sheets[view]),1)
        data[string(view,"_kernel")] = zeros(ComplexF64,n,n,length(times))
    end
    (; sheets, data)
end

function record_wigner!(w, rho, i, launch)
    for (view, sheets) in w.sheets
        w.data[string(view,"_kernel")][:,:,i] = slice_kernel(sheets, rho; launch)
    end
end

"""Combine native MASH bins with the quantum transforms on their own grids."""
function prepare_wigner_plot(root, figure, out)
    kind, view = WIGNER_VIEWS[figure]
    path = joinpath(root, "mash", kind)
    settings = TOML.parsefile(joinpath(path, "contract.toml"))["settings"]
    times = settings["figures"][kind*"_snapshots_fs"]
    if startswith(figure, "s")
        times = wigner_times(Symbol(kind), times, settings["dynamics"][kind*"_end_fs"], (view,))
    end
    data = npzread(joinpath(path, "wigner.npz"))
    saved = vec(data["wigner_times_fs"])
    idx = [only(findall(==(t), saved)) for t in times]
    payload = Dict{String,Any}("times_fs"=>times, "mash"=>data[string(view)][:,:,idx],
                              "mash_trace"=>data["mash_trace"][idx], "mash_ntraj"=>data["mash_ntraj"])
    torsion = view == :torsion
    for key in (torsion ? ("mash_phi_deg","mash_x_width") :
                          ("mash_x_edges","mash_px_edges","mash_phi_width_rad"))
        payload[key] = data[key]
    end
    grid = torsion ? "phi_grid" : "x_grid"
    key = string(view,"_kernel")
    paths = quantum_files(joinpath(root,"paper/raw"), kind)
    quantum = [npzread(file, [grid,"wigner_times_fs",key]) for file in paths]
    nodes = vec(first(quantum)[grid])
    for d in quantum
        vec(d[grid]) == nodes && vec(d["wigner_times_fs"]) == saved ||
            error("Inconsistent grids or times in $figure")
    end
    kernels = cat((d[key][:,:,idx] for d in quantum)...; dims=3)
    if torsion
        angles, momenta, field = torsional_wigner(nodes, kernels)
        payload["phi_deg"], payload["p_phi"] = angles, momenta
    else
        qmax, pmax = maximum(abs,nodes), pi/(nodes[2]-nodes[1])
        x = collect(range(-qmax,qmax; length=281))
        px = collect(range(-pmax,pmax; length=321))
        field = tuning_wigner(nodes,kernels,x,px)
        payload["x"], payload["px"] = x, px
    end
    all(isfinite,field) && all(isfinite,payload["mash"]) || error("Nonfinite $figure values")
    nt = length(times)
    for (i,method) in enumerate(quantum_methods(kind))
        payload[method] = field[:,:,(i-1)*nt+1:i*nt]
    end
    mkpath(out)
    target = joinpath(out, figure*".npz")
    npzwrite(target*".tmp.npz",payload)
    mv(target*".tmp.npz",target; force=true)
end
