"""
General DVR building blocks, independent of the 2S2M model.
Any number of nuclear coordinates (open interval -> sinc DVR, periodic angle
-> Fourier DVR) and any number of electronic states with a diabatic
potential sampled on the grid:

    x, dx = linear_grid(-7.0, 7.0, 64)
    Tx = KE_sinc(64, dx, 0.5 / mass)
    Tnuc = kron_sum([Tx, Tphi])
    H = assemble_diabatic_hamiltonian(Tnuc, Vdia)

Grid storage: with coordinates (x, phi) the flat index is
(ix - 1) * Nphi + ip. The last coordinate varies fastest, and the
electronic index is the slowest (block) index of the assembled Hamiltonian.
"""
module DVRCore

using LinearAlgebra
using SparseArrays

export KE_fourier_periodic
export KE_sinc
export assemble_diabatic_hamiltonian
export kron_sum
export linear_grid
export periodic_grid

"Uniform grid of n points including both endpoints, for sinc-DVR coordinates."
function linear_grid(lo::Real, hi::Real, n::Int)

    grid = collect(range(Float64(lo), Float64(hi); length = n))
    dx = grid[2] - grid[1]
    return grid, dx
end

"Uniform grid of n points on [lo, hi). The endpoint is identified with the start."
function periodic_grid(lo::Real, hi::Real, n::Int)

    grid = collect(range(Float64(lo), Float64(hi); length = n + 1))[1:(end-1)]
    dphi = grid[2] - grid[1]
    period = Float64(hi - lo)
    return grid, dphi, period
end

"""
Colbert-Miller sinc-DVR kinetic energy for an open coordinate:
T[i,i] = (1/2m) pi^2/(3 dx^2), T[i,j] = (1/2m) (-1)^(i-j) 2/((i-j)^2 dx^2).
`half_m_inv` is 1/(2m) in the same units as the potential.
"""
function KE_sinc(n::Int, dx::Float64, half_m_inv::Float64)
    T = zeros(Float64, n, n)
    coeff = half_m_inv / dx^2
    # @inbounds: i, j run inside 1:n of the freshly allocated T
    @inbounds for i = 1:n
        T[i, i] = coeff * pi^2 / 3.0
        for j = (i+1):n
            d = i - j
            val = coeff * (-1)^d * 2.0 / (d^2)
            T[i, j] = val
            T[j, i] = val
        end
    end
    return T
end

"""
Fourier DVR kinetic energy for a periodic coordinate: the exact plane-wave
energies (1/2m) k^2, k = 2 pi f / period, transformed to the grid.
"""
function KE_fourier_periodic(n::Int, period::Float64, half_m_inv::Float64)
    # FFT frequency ordering: 0, 1, ..., n/2, -(n/2 - 1), ..., -1
    freqs = [k <= n ÷ 2 ? k : k - n for k = 0:(n-1)]
    k_vals = 2pi .* freqs ./ period
    ke = half_m_inv .* k_vals .^ 2

    # T[j,l] depends only on d=j-l. Evaluating each signed displacement once
    # gives the complete matrix with O(n^2) arithmetic and a fixed summation
    # order for every displacement.
    by_displacement = zeros(Float64, 2n - 1)
    @inbounds for d = (-(n-1)):(n-1)
        val = 0.0
        for idx in eachindex(freqs)
            val += ke[idx] * cos(2pi * freqs[idx] * d / n)
        end
        by_displacement[d+n] = val / n
    end

    T = zeros(Float64, n, n)
    @inbounds for j = 1:n, l = 1:n
        T[j, l] = by_displacement[j-l+n]
    end
    return T
end

"""
Kronecker sum T1 (+) T2 (+) ... = T1 x I x ... + I x T2 x ... + ... gives the
multi-coordinate kinetic energy on the tensor-product grid (last coordinate
fastest).
"""
function kron_sum(operators::AbstractVector)

    dims = [size(T, 1) for T in operators]

    total = spzeros(Float64, prod(dims), prod(dims))
    for axis in eachindex(operators)
        factors = [
            axis == j ? sparse(operators[j]) : sparse(I, dims[j], dims[j]) for
            j in eachindex(operators)
        ]
        term = factors[1]
        for j = 2:length(factors)
            term = kron(term, factors[j])
        end
        total .+= term
    end
    return total
end

"""
Assemble the vibronic Hamiltonian from the nuclear kinetic matrix (Nd x Nd)
and the diabatic potential on the grid, Vdia[a, b, g]. The result is an
ns * Nd block matrix: T plus diagonal potential on the electronic diagonal
blocks, diagonal couplings off it.
"""
function assemble_diabatic_hamiltonian(Tnuc, Vdia::Array{Float64,3})
    ns, _, nd = size(Vdia)

    blocks = Matrix{SparseMatrixCSC{Float64,Int}}(undef, ns, ns)
    Tsp = sparse(Tnuc)
    for a = 1:ns, b = 1:ns
        Vab = spdiagm(0 => vec(Vdia[a, b, :]))
        blocks[a, b] = a == b ? Tsp + Vab : Vab
    end
    rows = [hcat(blocks[a, :]...) for a = 1:ns]
    return vcat(rows...)
end

end # module DVRCore
