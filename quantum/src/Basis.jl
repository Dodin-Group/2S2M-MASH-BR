"""Symmetry reduction and partial eigensolves for real symmetric Hamiltonians."""
module Basis
using LinearAlgebra, SparseArrays
export reflection_permutation,
    parity_sector_transforms,
    canonicalize_eigenvectors!,
    dense_partial_eigenpairs,
    parity_block_eigenpairs,
    eigenpair_residuals
const PARITY_SECTOR_MINIMUM_BUFFER = 64

# Permutation mapping every torsional grid point to its image under
# phi -> -phi (modulo the period) on the reflection-symmetric DVR grid.
function reflection_permutation(phi::AbstractVector, phi_lo::Real, phi_hi::Real)
    period = Float64(phi_hi - phi_lo)
    wrap(value) = Float64(phi_lo) + mod(value - Float64(phi_lo), period)
    distance(a, b) = abs(mod(a - b + period / 2, period) - period / 2)
    reflected = wrap.(-Float64.(phi))
    permutation = [argmin(distance.(Float64.(phi), target)) for target in reflected]

    return permutation
end


# Sparse isometries whose columns span the positive- and negative-parity
# sectors of an involutory permutation. Fixed points, when present on custom
# grids, belong only to the positive sector.
function parity_sector_transforms(permutation::AbstractVector{<:Integer})
    dimension = length(permutation)

    seen = falses(dimension)
    plus_rows = Int[]
    plus_columns = Int[]
    plus_values = Float64[]
    minus_rows = Int[]
    minus_columns = Int[]
    minus_values = Float64[]
    plus_count = 0
    minus_count = 0
    pair_amplitude = inv(sqrt(2.0))

    for first in eachindex(permutation)
        seen[first] && continue
        second = permutation[first]
        if first == second
            plus_count += 1
            push!(plus_rows, first)
            push!(plus_columns, plus_count)
            push!(plus_values, 1.0)
            seen[first] = true
            continue
        end

        plus_count += 1
        minus_count += 1
        push!(plus_rows, first, second)
        push!(plus_columns, plus_count, plus_count)
        push!(plus_values, pair_amplitude, pair_amplitude)
        push!(minus_rows, first, second)
        push!(minus_columns, minus_count, minus_count)
        push!(minus_values, pair_amplitude, -pair_amplitude)
        seen[first] = true
        seen[second] = true
    end

    plus = sparse(plus_rows, plus_columns, plus_values, dimension, plus_count)
    minus = sparse(minus_rows, minus_columns, minus_values, dimension, minus_count)

    return (; plus, minus)
end


# Fix the arbitrary sign of each eigenvector deterministically (entry of
# largest magnitude made positive). This keeps cached bases reproducible.
function canonicalize_eigenvectors!(vectors::AbstractMatrix{<:Real})
    for column in axes(vectors, 2)
        pivot = argmax(abs.(view(vectors, :, column)))
        vectors[pivot, column] < 0 && (vectors[:, column] .*= -1)
    end
    return vectors
end

# Materialise one parity block at a time and ask LAPACK for only the requested
# lowest eigenpairs. Sequential sector solves bound peak dense storage to one
# half-sized Hamiltonian plus its retained vectors.
function dense_partial_eigenpairs(H, count::Int)

    dense = Matrix(H)
    factorization = eigen!(Symmetric(dense), 1:count)
    return (values = Float64.(factorization.values), vectors = Float64.(factorization.vectors))
end

# Project the DVR Hamiltonian through exact reflection-parity isometries, solve
# both reduced symmetric blocks, and merge their energies globally. Each block
# is computed beyond half the requested total. If the merged cutoff exhausts
# either partial sector spectrum, that sector alone is enlarged until the
# cutoff is bracketed. This guarantees the lowest global `count` states without
# assuming equal state counts in the two parity sectors.
function parity_block_eigenpairs(H, permutation::AbstractVector{<:Integer}, count::Int)
    dimension = size(H, 1)

    transforms = parity_sector_transforms(permutation)
    plus_block = sparse(transpose(transforms.plus) * H * transforms.plus)
    minus_block = sparse(transpose(transforms.minus) * H * transforms.minus)
    dropzeros!(plus_block)
    dropzeros!(minus_block)

    buffer = max(PARITY_SECTOR_MINIMUM_BUFFER, cld(count, 20))
    initial = cld(count, 2) + buffer
    plus_request = min(size(plus_block, 1), initial)
    minus_request = min(size(minus_block, 1), initial)
    plus = dense_partial_eigenpairs(plus_block, plus_request)
    GC.gc()
    minus = dense_partial_eigenpairs(minus_block, minus_request)

    selected_order = Int[]
    while true
        merged_values = vcat(plus.values, minus.values)

        order = sortperm(merged_values)
        selected_order = order[1:count]
        plus_selected = Base.count(<=(length(plus.values)), selected_order)
        minus_selected = Base.count(>(length(plus.values)), selected_order)
        need_more_plus =
            plus_selected == length(plus.values) && length(plus.values) < size(plus_block, 1)
        need_more_minus =
            minus_selected == length(minus.values) && length(minus.values) < size(minus_block, 1)
        !need_more_plus && !need_more_minus && break

        if need_more_plus
            plus_request = min(size(plus_block, 1), plus_request + buffer)
            plus = dense_partial_eigenpairs(plus_block, plus_request)
            GC.gc()
        end
        if need_more_minus
            minus_request = min(size(minus_block, 1), minus_request + buffer)
            minus = dense_partial_eigenpairs(minus_block, minus_request)
            GC.gc()
        end
    end

    plus_length = length(plus.values)
    merged_values = vcat(plus.values, minus.values)
    selected_values = merged_values[selected_order]
    vectors = Matrix{Float64}(undef, dimension, count)

    plus_destinations = findall(<=(plus_length), selected_order)
    plus_indices = selected_order[plus_destinations]
    vectors[:, plus_destinations] .= transforms.plus * plus.vectors[:, plus_indices]

    minus_destinations = findall(>(plus_length), selected_order)
    minus_indices = selected_order[minus_destinations] .- plus_length
    vectors[:, minus_destinations] .= transforms.minus * minus.vectors[:, minus_indices]

    return (values = selected_values, vectors = vectors)
end

# Residuals |H v - lambda v| for every eigenpair, in blocks to bound the
# memory of the dense products.
function eigenpair_residuals(
    H,
    vectors::AbstractMatrix,
    values::AbstractVector;
    block_size::Int = 32,
)
    residuals = zeros(Float64, length(values))
    for first_column = 1:block_size:length(values)
        columns = first_column:min(first_column+block_size-1, length(values))
        block = @view vectors[:, columns]
        residual = H * block - block * Diagonal(values[columns])
        residuals[columns] .= vec(sqrt.(sum(abs2, residual; dims = 1)))
    end
    return residuals
end


end
