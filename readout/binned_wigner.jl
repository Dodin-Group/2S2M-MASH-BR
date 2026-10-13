# This is a finite-bin approximation to the two-coordinate inverse-Wigner
# kernel, not an exact continuum transform or a positive-state construction.
# Basis input: real (2*nx*nphi,n), S0 then S1, phi fastest. Positive-parity
# folding preserves every retained eigenstate. Float64 histogram sums are
# rounded to ComplexF32, transformed in Float64, then projected with Float32
# real BLAS. Nuclear normalisation uses Nvalid in-domain records, unlike the
# Ntotal coordinate histograms. Comparison trace normalisation happens later.
"""Midpoint/momentum-bin inverse-Wigner readout on the molecular DVR."""
struct GridWigner
    nx::Int
    nphi::Int
    npx::Int
    npp::Int
    nq::Int
    np::Int
    batch_q::Int
    phi0::Float64
    dphi::Float64
end

"""Set midpoint and periodic momentum-bin counts from the uniform molecular grid."""
function GridWigner(x, phi; batch_q = 64)
    nx, nphi = length(x), length(phi)

    dphi = phi[2] - phi[1]

    npx, npp = 2nx - 1, nphi
    GridWigner(nx, nphi, npx, npp, npx * 2nphi, npx * npp, batch_q, Float64(phi[1]), Float64(dphi))
end

"""Reusable FFT/projection workspace. Reconstruction mutates buffers, not the basis."""
struct BinnedReadout{P}
    grid::GridWigner
    basis::Tuple{Matrix{Float32},Matrix{Float32}}
    orbits::Vector{Int}
    nphi_reduced::Int
    phases::Matrix{ComplexF32}
    histogram::Array{ComplexF64,3}
    characteristic::Array{ComplexF32,3}
    fft_plan::P
    kernel::Matrix{ComplexF32}
    real_kernel::Matrix{Float32}
    product::Matrix{Float32}
    projected::Matrix{Float32}
end

"""Readout for the real positive-parity basis on the paper's even phi grid.
The grid has no reflection-fixed nodes. Every angular orbit contains two nodes.
"""
function BinnedReadout(g::GridWigner, vectors)
    nd = g.nx * g.nphi

    mirror = [mod(round(Int, -2g.phi0 / g.dphi) - p, g.nphi) + 1 for p = 0:(g.nphi-1)]
    representatives = findall(p -> p < mirror[p], 1:g.nphi)
    nr = length(representatives)
    orbits = zeros(Int, g.nphi)
    for (i, p) in enumerate(representatives)
        orbits[p] = i
        orbits[mirror[p]] = i
    end
    # Folding is an exact basis identity, not removal of vibronic states.
    rows = [ix*g.nphi+p for ix = 0:(g.nx-1) for p in representatives]
    scale = sqrt(2.0)
    basis = (
        Matrix{Float32}(undef, length(rows), size(vectors, 2)),
        Matrix{Float32}(undef, length(rows), size(vectors, 2)),
    )
    for k in axes(vectors, 2), (i, row) in enumerate(rows)
        basis[1][i, k] = Float32(scale*vectors[row, k])
        basis[2][i, k] = Float32(scale*vectors[row+nd, k])
    end
    phases = Matrix{ComplexF32}(undef, g.npx, g.npp)
    for phi_offset = (-g.nphi÷2):(g.nphi÷2-1), dx = (-g.nx+1):(g.nx-1)
        angle = Float32(dx)*Float32(pi/g.npx) + Float32(phi_offset)*Float32(pi/g.npp)
        phases[dx+g.nx, phi_offset+g.nphi÷2+1] = complex(cos(angle), sin(angle))
    end
    hist = zeros(ComplexF64, g.npp, g.npx, g.batch_q)
    FFTW.set_num_threads(Threads.nthreads())
    plan = plan_bfft!(hist, (1, 2); flags = FFTW.ESTIMATE)
    d, n = g.nx*nr, size(vectors, 2)
    BinnedReadout(
        g,
        basis,
        orbits,
        nr,
        phases,
        hist,
        zeros(ComplexF32, size(hist)),
        plan,
        zeros(ComplexF32, d, d),
        zeros(Float32, d, d),
        zeros(Float32, d, n),
        zeros(Float32, n, n),
    )
end

"""Counting-sort record indices by midpoint and return order, counts and group offsets."""
function group_midpoints(frame::CollectedFrame, g)
    counts = zeros(Int, g.nq)
    for r in frame.records
        counts[Int(r.key)÷g.np+1] += 1
    end
    offsets = vcat(1, 1 .+ cumsum(counts))
    valid = offsets[end] - 1
    # The nuclear kernel is normalised by the number of in-domain records.
    # An empty frame has no reconstructible response and must not divide by zero.
    valid > 0 || error("No valid trajectory records")
    order = Vector{Int32}(undef, valid)
    cursors = copy(offsets[1:(end-1)])
    for (i, r) in enumerate(frame.records)
        q = Int(r.key)÷g.np+1
        order[cursors[q]] = i
        cursors[q] += 1
    end
    order, counts, offsets
end

"""Fill momentum histograms for midpoint batch `qs` and component 00, 11 or 01."""
function fill_histogram!(reader, frame, order, offsets, qs, component)
    h, g = reader.histogram, reader.grid
    fill!(h, 0)
    Threads.@threads for local_q in eachindex(qs)
        q = qs[local_q]
        @inbounds for i = offsets[q]:(offsets[q+1]-1)
            r = frame.records[order[i]]
            value = if component == 1
                complex(r.w00)
            elseif component == 2
                complex(frame.traces[Int(r.trajectory)+1] - r.w00)
            else
                complex(r.re01, r.im01)
            end
            p = Int(r.key) % g.np
            h[p%g.npp+1, p÷g.npp+1, local_q] += value
        end
    end
    # The finite-bin readout rounds accumulated weights to ComplexF32 before FFT.
    # The FFT itself uses ComplexF64 scratch to control transform roundoff.
    @inbounds for i in eachindex(h)
        h[i] = ComplexF32(h[i])
    end
end

"""Accumulate the transformed midpoint batch into the parity-folded nuclear kernel."""
function fill_kernel!(reader, qs)
    g, k, c, phase = reader.grid, reader.kernel, reader.characteristic, reader.phases
    nr, orbits = reader.nphi_reduced, reader.orbits
    scale = 0.5f0
    # Each worker owns whole x-column blocks, including their parity partners.
    Threads.@threads for jx = 0:(g.nx-1)
        @inbounds for (local_q, q) in enumerate(qs)
            qx, qp = divrem(q-1, 2g.nphi)
            ix = qx-jx
            0 <= ix < g.nx || continue
            dx = ix-jx
            for jp = 0:(g.nphi-1)
                ip = mod(qp-jp, g.nphi)
                phi_offset = mod(ip-jp+g.nphi÷2, g.nphi)-g.nphi÷2
                mod(2jp+phi_offset, 2g.nphi) == qp || continue
                value =
                    c[mod(phi_offset, g.npp)+1, mod(dx, g.npx)+1, local_q] *
                    phase[dx+g.nx, phi_offset+g.nphi÷2+1]
                k[ix*nr+orbits[ip+1], jx*nr+orbits[jp+1]] += scale*value
            end
        end
    end
end

"""Return a vibronic block V_left' * kernel * V_right using reusable real BLAS buffers."""
function project!(reader, component)
    left = reader.basis[component == 3 ? 1 : component]
    right = reader.basis[component == 3 ? 2 : component]
    block = zeros(ComplexF64, size(reader.projected))
    for (extract, coefficient) in ((real, 1.0+0im), (imag, 0.0+1im))
        reader.real_kernel .= extract.(reader.kernel)
        mul!(reader.product, reader.real_kernel, right)
        mul!(reader.projected, transpose(left), reader.product)
        block .+= coefficient .* reader.projected
    end
    # Reject FFT/BLAS overflow before it is symmetrised into an apparent operator.
    all(isfinite, block) || error("Nonfinite inverse-Wigner projection")
    block
end

"""
Reconstruct a Hermitian complete vibronic quasi-density from one compact MASH frame.
Uses the binned inverse-Wigner transform and 1/Nvalid nuclear normalisation.
Does not trace-normalise, remove the ground state or enforce positivity.
Returns a new ComplexF64 matrix. All reader scratch buffers are overwritten.
"""
function reconstruct!(reader::BinnedReadout, frame::CollectedFrame)
    g = reader.grid
    order, counts, offsets = group_midpoints(frame, g)
    occupied = findall(!iszero, counts)
    valid = length(order)
    rho = zeros(ComplexF64, size(reader.projected))
    scale = Float32(g.np / valid)
    for component = 1:3
        fill!(reader.kernel, 0)
        for lo = 1:g.batch_q:length(occupied)
            qs = view(occupied, lo:min(lo+g.batch_q-1, length(occupied)))
            fill_histogram!(reader, frame, order, offsets, qs, component)
            reader.fft_plan * reader.histogram
            @inbounds for i in eachindex(reader.characteristic)
                reader.characteristic[i] = ComplexF32((reader.histogram[i]/g.np)*scale)
            end
            fill_kernel!(reader, qs)
        end
        block = project!(reader, component)
        rho .+= component < 3 ? block : block + block'
    end
    (rho+rho')/2
end
