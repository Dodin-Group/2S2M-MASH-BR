"""Evaluate both electronic components of the retained eigenvectors at the second CI."""
function ci_vectors(x, phi, vectors, model)
    # The second conical intersection is at 266.70 degrees for the paper parameters.
    angle = 2pi - acos(1 - 2(model.E1-model.E0)/(model.W0+model.W1))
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

function ci_kernel(sheets, rho; launch=nothing)
    # Equal torsional angles integrate out the torsional momentum. Sum the two diabatic diagonals to trace out the electrons.
    trace_rho = real(tr(rho))
    isfinite(trace_rho) && trace_rho > 0 || error("Cannot normalise the full Wigner state: trace = $trace_rho")
    # Evaluate the pure quantum launch from amplitudes before adding the propagated change.
    # For MASH, contract the full sampled operator at every time.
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
integral have already been taken in ci_kernel. Units use ħ = 1.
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

"""Prepare the final (x,pₓ,time,method) arrays for Figures 4 and 7 from saved paper kernels."""
function prepare_wigner_plot(root, kind, out)
    kind in ("fc","rad") || error("Unknown preparation: $kind")
    paths = [joinpath(root, "mash", kind, "wigner.npz"),
             quantum_files(joinpath(root, "paper/raw"), kind)...]
    snapshots = [npzread(path, ["x_grid","wigner_times_fs","wigner_kernel"]) for path in paths]
    nodes, times = vec(snapshots[1]["x_grid"]), vec(snapshots[1]["wigner_times_fs"])
    nt, n = length(times), length(nodes)
    nt == 4 && all(>(0),diff(times)) || error("Expected four increasing Wigner snapshot times")
    for d in snapshots
        vec(d["x_grid"]) == nodes && vec(d["wigner_times_fs"]) == times ||
            error("The Wigner grids or times disagree across methods")
        size(d["wigner_kernel"]) == (n,n,nt) || error("Invalid Wigner kernel dimensions")
    end
    # All three methods use the same spatial grid and the full sinc momentum band.
    qmax, pmax = maximum(abs,nodes), pi/(nodes[2]-nodes[1])
    x = collect(range(-qmax,qmax; length=281))
    px = collect(range(-pmax,pmax; length=321))
    kernels = cat((d["wigner_kernel"] for d in snapshots)...; dims=3)
    field = reshape(tuning_wigner(nodes,kernels,x,px), length(x), length(px), nt, length(paths))
    all(isfinite,field) || error("Nonfinite Wigner values for $kind")
    mkpath(out)
    # Save the plotted arrays in fc_wigner.npz or rad_wigner.npz. The source archives retain the kernels.
    path = joinpath(out,"$(kind)_wigner.npz")
    mktempdir(out) do tmp
        file = joinpath(tmp,"snapshot.npz")
        npzwrite(file,Dict("x"=>x, "px"=>px, "times_fs"=>times, "wigner"=>field))
        mv(file,path;force=true)
    end
    path
end
