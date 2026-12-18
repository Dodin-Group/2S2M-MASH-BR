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
    # Evaluate both sides at the same fixed coordinate and trace out the two diabatic states.
    trace_rho = real(tr(rho))
    isfinite(trace_rho) && trace_rho > 0 || error("Cannot normalise the selected Wigner operator: trace = $trace_rho")
    # Evaluate the pure quantum launch from amplitudes before adding the propagated change.
    # For MASH, contract the supplied sampled operator directly at every time.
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

"""Transform saved kernels in MASH, BR/PSBR, SBR order for either Wigner view."""
function prepare_wigner_plot(root, kind, out; torsion=false)
    kind in ("fc","rad") || error("Unknown preparation: $kind")
    paths = [joinpath(root, "mash", kind, "wigner.npz"),
             quantum_files(joinpath(root, "paper/raw"), kind)...]
    grid, key = torsion ? ("phi_grid","torsion_kernel") : ("x_grid","wigner_kernel")
    snapshots = [npzread(path, [grid,"wigner_times_fs",key]) for path in paths]
    nodes, times = vec(snapshots[1][grid]), vec(snapshots[1]["wigner_times_fs"])
    nt, n = length(times), length(nodes)
    nt == 4 && all(>(0),diff(times)) || error("Expected four increasing Wigner snapshot times")
    for d in snapshots
        vec(d[grid]) == nodes && vec(d["wigner_times_fs"]) == times ||
            error("The Wigner grids or times disagree across methods")
        size(d[key]) == (n,n,nt) || error("Invalid Wigner kernel dimensions")
    end
    kernels = cat((d[key] for d in snapshots)...; dims=3)
    if torsion
        # fc_torsion.npz and rad_torsion.npz store Wigner values in (p_phi, angle, time, method) order.
        angles, p, field = torsional_wigner(nodes, kernels)
        axes_data = Dict("phi_deg"=>angles, "p_phi"=>p)
        name = "torsion"
    else
        qmax, pmax = maximum(abs,nodes), pi/(nodes[2]-nodes[1])
        x = collect(range(-qmax,qmax; length=281))
        px = collect(range(-pmax,pmax; length=321))
        field = tuning_wigner(nodes,kernels,x,px)
        axes_data = Dict("x"=>x, "px"=>px)
        name = "wigner"
    end
    all(isfinite,field) || error("Nonfinite Wigner values for $kind")
    field = reshape(field, size(field,1), size(field,2), nt, length(paths))
    mkpath(out)
    path = joinpath(out,"$(kind)_$name.npz")
    mktempdir(out) do tmp
        file = joinpath(tmp,"snapshot.npz")
        npzwrite(file,Dict(axes_data..., "times_fs"=>times, "wigner"=>field))
        mv(file,path;force=true)
    end
    path
end
