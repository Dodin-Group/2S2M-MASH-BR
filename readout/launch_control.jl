# The full MASH ensemble supplies X(t). The launch control variate uses two
# equal groups. Estimate each group’s coefficient from trajectories in the other group.
# Figures 4, 5, 8, 9 and 10 share this readout. Densities and yields use the trajectories
# directly. All matrices here precede trace normalisation.

"""Estimate the Fourier coefficients of a centred Gaussian from its sampled draws.

For k independent copies, sum(Z_i)/sqrt(k) has the same distribution as Z.
Estimate the k cosine means on disjoint draws and multiply them mode by mode.
"""
function launch_cf(draws, period, modes)
    k = 8
    length(draws) >= k || error("Each group needs at least eight launches")
    sums = zeros(modes, k)
    for (i, value) in enumerate(draws)
        group = mod1(i, k)
        c = cos(2pi * value / (period * sqrt(k)))
        # Cosine recurrence generates all harmonics from one call to cos.
        previous, current = 1.0, c
        @inbounds for j in 1:modes
            sums[j, group] += current
            previous, current = current, muladd(2c, current, -previous)
        end
    end
    counts = [length(group:k:length(draws)) for group in 1:k]
    vec(prod(sums ./ counts'; dims = 2))
end

"""Integrate the truncated Fourier series across uniform bins centred at offset + i*step."""
function launch_marginal(draws, period, step, offset, count, modes)
    cf = launch_cf(draws, period, modes)
    map(0:count-1) do i
        centre = offset + i * step
        terms = sum(j -> cf[j] * sinc(step*j/period) * cospi(2j*centre/period), 1:modes)
        step / period * (1 + 2terms)
    end
end

# Gauss–Legendre nodes resolve the geometry-dependent electronic state inside a position bin.
function launch_position_nodes(q, period, h, start, n, modes, order)
    cf = launch_cf(q, period, modes)
    rule = eigen(SymTridiagonal(zeros(order), [j/sqrt(4j*j-1) for j in 1:order-1]))
    nodes = [start + (i-1+z/2)*h for z in rule.values, i in 1:n]
    mass = similar(nodes)
    for i in 1:n, j in 1:order
        terms = sum(f -> cf[f] * cospi(2*f*nodes[j,i]/period), eachindex(cf))
        mass[j,i] = h / period * rule.vectors[1,j]^2 * (1 + 2terms)
    end
    nodes, mass
end

function launch_momentum_factor(p, h, n)
    dp = 2pi / (h*n)
    mass = launch_marginal(p, 2pi/h, dp, dp/2, n, n)
    [sum(mass[j+1] * cospi(2l*(j+0.5)/n) for j in 0:n-1) for l in 0:n-1]
end

"""Build P from the independent nuclear marginals and the conditional electronic mean."""
function launch_product(reader, z, x, phi, kind, model)
    g = reader.grid
    dx, df = x[2]-x[1], phi[2]-phi[1]
    order = 10
    qx, mx = launch_position_nodes(z[1,:], g.npx*dx, dx/2, x[1], g.npx, 2g.npx, order)
    angles = rem2pi.(z[2,:], RoundNearest)
    qf, mf = launch_position_nodes(angles, 2pi, df/2, phi[1], 2g.nphi, 2g.nphi, order)
    # The three real components are rho00, rho11 and rho01 in the fixed diabatic basis.
    H = zeros(2g.nphi, g.npx, 3)
    for i in axes(qx,2), j in axes(qf,2), a in axes(qx,1), b in axes(qf,1)
        sx, _, sz = kind == :fc ? (0., 0., -1.) : radiative_bloch(model, (qx[a,i], qf[b,j]))
        state = ((1+sz)/2, (1-sz)/2, sx/2)
        for c in 1:3
            H[j,i,c] += mx[a,i] * mf[b,j] * state[c]
        end
    end
    bx = launch_momentum_factor(z[3,:], dx, g.npx)
    bf = launch_momentum_factor(z[4,:], df, g.nphi)
    project_launch(reader, H, bx, bf)
end

# Contract the separable momentum factors with the same parity-folded DVR as the histogram.
function project_launch(reader, H, bx, bf)
    g = reader.grid
    result = zeros(ComplexF64, size(reader.projected))
    nr, n = reader.nphi_reduced, g.nphi
    for c in 1:3
        Q = view(H, :, :, c)
        iszero(norm(Q)) && continue
        kernel = reader.kernel
        fill!(kernel, 0)
        Threads.@threads for jx in 0:g.nx-1
            @inbounds for jp in 0:n-1, ix in 0:g.nx-1, ip in 0:n-1
                lag = mod(ip-jp+n÷2, n) - n÷2
                midpoint = mod(2jp+lag, 2n) + 1
                row = ix*nr + reader.orbits[ip+1]
                col = jx*nr + reader.orbits[jp+1]
                kernel[row,col] += 0.5 * Q[midpoint,ix+jx+1] * bx[abs(ix-jx)+1] * bf[abs(lag)+1]
            end
        end
        block = project!(reader, c)
        result .+= c == 3 ? block + block' : block
    end
    (result + result') / 2
end

# Subtract odd from even IDs within the pilot sample, bin by bin. Missing records have zero weight.
const PILOT_SIZE = 32_000

function launch_contrast(frame, firstid, n)
    bins = Dict{UInt32,NTuple{4,Float64}}()
    for r in frame.records
        i = Int(r.trajectory) - firstid
        0 <= i < n || continue
        w = (r.w00, frame.traces[firstid+i+1] - r.w00, r.re01, r.im01)
        bins[r.key] = get(bins, r.key, (0., 0., 0., 0.)) .+ (iseven(i) ? w : .-w)
    end
    bins
end

# Both off-diagonal entries contribute to the Hilbert–Schmidt inner product.
function launch_inner(A, B)
    total = 0.0
    for (key, a) in A
        b = get(B, key, (0., 0., 0., 0.))
        total += a[1]*b[1] + a[2]*b[2] + 2*(a[3]*b[3] + a[4]*b[4])
    end
    total
end

function launch_reference(reader, frame, z, x, phi, kind, model)
    N = length(frame.traces)
    iseven(N) && size(z) == (8,N) || error("Expected two equal launch samples")
    n = N ÷ 2
    map((0,n)) do offset
        # Y is the sampled joint histogram. P uses the same draws, factorised at launch.
        records = filter(r -> offset <= r.trajectory < offset+n, frame.records)
        Y = (length(records)/n) .* reconstruct!(reader, CollectedFrame(records, frame.traces))
        P = launch_product(reader, view(z, :, offset+1:offset+n), x, phi, kind, model)
        firstid = n - offset
        pilot = launch_contrast(frame, firstid, min(n, PILOT_SIZE))
        (; Y, P, pilot, firstid)
    end
end

function launch_slope(frame, control)
    n = min(length(frame.traces) ÷ 2, PILOT_SIZE)
    current = launch_contrast(frame, control.firstid, n)
    variance = launch_inner(control.pilot, control.pilot)
    iszero(variance) ? 0.0 : launch_inner(current, control.pilot) / variance
end

"""Apply X(t) + β(t)(P − Y) to each half and average, using every launch once in X(t)."""
function reconstruct_controlled!(reader, frame, control)
    N = length(frame.traces)
    X = (length(frame.records)/N) .* reconstruct!(reader, frame)
    for c in control
        beta = launch_slope(frame, c)
        @. X += (beta/2) * (c.P - c.Y)
    end
    X
end

function launch_control(reader, z, basis, config, kind)
    kind in (:fc, :rad) || error("Expected :fc or :rad")
    raw = compact_records(reshape(z, 8, 1, :), 1, 1, config)
    frame = CollectedFrame(collect(reinterpret(CompactRecord, raw)), z[5,:] + z[6,:])
    x, phi = vec(basis["x"]), vec(basis["phi"])
    launch_reference(reader, frame, z, x, phi, kind, Bath.MolecularBath(config))
end
