"""
Pollard--Friesner Bloch-Redfield engine in a supplied energy eigenbasis.

Real coupling matrices and real one-sided bath-correlation transforms build
the factors used by the full nonsecular phonon Redfield action, without storing a
four-index Redfield tensor. No molecular model or bath spectrum is assumed.
Bplus/pi is the supplied correlation transform in the same energy units as energies.

The same factors give SBR population rates and independent coherence decay.
SBR populations use RK4 here. The full phonon BR right-hand side is passed to
Lawson.jl by the caller. Full phonon BR retains population--coherence feedback
absent in SBR. Times are native tau=t/(hbar/eV). omega contains gaps in eV.
"""
module PollardFriesner

using LinearAlgebra

export build_factorized_br_ingredients
export secular_rate_matrix_from_Bplus
export BRWorkspace
export apply_factorized_br_rhs!
export factorized_br_operators
export fill_coherent_secular_density_matrix!
export project_density_matrix!
export project_population_vector!
export propagate_population!
export secular_coherence_coefficients

function build_factorized_br_ingredients(
    Aops::Vector{<:AbstractMatrix},
    Bplus::Vector{<:AbstractMatrix},
    energies::AbstractVector{<:Real},
)
    # Fold the one-sided correlations Bplus/pi into Pplus and Pminus. Each independent phonon bath
    # contributes one pair of loss products to the full Redfield generator.
    Pplus=[Matrix{Float64}(Aops[a] .* (Bplus[a] ./ pi)) for a in eachindex(Aops)]
    Pminus=[Matrix{Float64}(Aops[a] .* transpose(Bplus[a] ./ pi)) for a in eachindex(Aops)]
    Lambda_plus=[Matrix{Float64}(Aops[a]*Pplus[a]) for a in eachindex(Aops)]
    Lambda_minus=[Matrix{Float64}(Pminus[a]*Aops[a]) for a in eachindex(Aops)]
    omega_matrix=Float64[
        energies[i]-energies[j] for i in eachindex(energies), j in eachindex(energies)
    ]
    Pplus, Pminus, Lambda_plus, Lambda_minus, omega_matrix
end

"""SBR directional rates W[i,k] in native time units. Columns sum to zero.
The two conjugate Redfield gain terms give 2|A|^2*J*f_T. Divide by HBAR_EV_FS
for fs^-1. No bath-strength rescaling is applied.
"""
function secular_rate_matrix_from_Bplus(
    Aops::Vector{<:AbstractMatrix},
    Bplus::Vector{<:AbstractMatrix},
)
    N=size(Aops[1], 1)
    W=zeros(Float64, N, N)
    # Phonon SBR keeps population-to-population transitions and their directional thermal rates.
    @inbounds for a in eachindex(Aops)
        A=Aops[a]
        Bp=Bplus[a]
        for k = 1:N, i = 1:N
            i==k && continue
            W[i, k]+=2*A[i, k]^2*Bp[i, k]/pi
        end
    end
    @inbounds for k = 1:N
        W[k, k]=-sum(view(W, :, k))
    end
    W
end

"Temporary storage used by the dense phonon BR right-hand side."
struct BRWorkspace
    tmp1::Matrix{ComplexF64}
end

BRWorkspace(N::Int) = BRWorkspace(zeros(ComplexF64, N, N))

"Hermitise and trace-normalise rho in place after a step without imposing positivity."
function project_density_matrix!(rho::Matrix{ComplexF64})
    rho .= 0.5 .* (rho .+ rho')
    trace = real(sum(view(rho, diagind(rho))))
    # Check the propagated trace before normalising the Hermitian density matrix.
    isfinite(trace) && abs(trace) > 0 || error("Propagated density has invalid trace")
    rho ./= trace
    return nothing
end

"Restore unit total population after one SBR step."
function project_population_vector!(p::Vector{Float64})
    total = sum(p)
    # Check that the total SBR population is finite and nonzero before normalisation.
    isfinite(total) && abs(total) > 0 || error("Propagated populations have invalid total")
    p ./= total
    return nothing
end

"""
Convert supplied Pollard--Friesner factors into the dense operator blocks used by the
full phonon BR right-hand side, precomputing the summed loss operators M_plus/M_minus.
"""
function factorized_br_operators(; Aops, Pplus, Pminus, Lambda_plus_ops, Lambda_minus_ops, omega)
    return (
        Aops = map(x -> ComplexF64.(Matrix(x)), Aops),
        # The coupling and right-acting loss blocks are real in this eigenbasis; retain real storage
        # for those factors.
        Pplus = map(x -> ComplexF64.(Matrix(x)), Pplus),
        Pminus = map(Matrix{Float64}, Pminus),
        Lambda_plus_ops = map(Matrix{Float64}, Lambda_plus_ops),
        Lambda_minus_ops = map(Matrix{Float64}, Lambda_minus_ops),
        M_plus = ComplexF64.(reduce(+, Lambda_plus_ops)),
        M_minus = reduce(+, Lambda_minus_ops),
        omega = Matrix{Float64}(omega),
    )
end

"""
Exponential coefficients such that, in the secular approximation, each
initial coherence evolves independently as
rho[i, j](t) = rho[i, j](0) exp(coeff[i, j] t): the coherent phase
-i omega_ij plus the bath-induced decay from the diagonal factor entries.
Used to reconstruct SBR density matrices at the saved population times.
"""
function secular_coherence_coefficients(ops)
    N = size(ops.omega, 1)
    coeff = Matrix{ComplexF64}(undef, N, N)
    @. coeff = -1im * ops.omega

    for a in eachindex(ops.Aops)
        A = ops.Aops[a]
        Pp = ops.Pplus[a]
        Pm = ops.Pminus[a]
        Lp = ops.Lambda_plus_ops[a]
        Lm = ops.Lambda_minus_ops[a]

        Ad = diag(A)
        Ppd = diag(Pp)
        Pmd = diag(Pm)
        Lpd = diag(Lp)
        Lmd = diag(Lm)

        # Accumulate the phonon contribution to the independent SBR damping of each prepared
        # coherence.
        Threads.@threads for j = 1:N
            @inbounds for i = 1:N
                i == j && continue
                coeff[i, j] += Ppd[i] * Ad[j] + Ad[i] * Pmd[j] - Lpd[i] - Lmd[j]
            end
        end
    end

    # Population evolution is supplied separately by the SBR rate equation.
    Threads.@threads for i = 1:N
        @inbounds coeff[i, i] = 0.0 + 0.0im
    end

    return coeff
end

"""
Secular density matrix at time t: propagated populations p_snap on the
diagonal, initial coherences decayed/rotated by exp(coeff t) off it,
renormalised if the populations do not sum exactly to one.
"""
function fill_coherent_secular_density_matrix!(
    rho::Matrix{ComplexF64},
    rho0::Matrix{ComplexF64},
    coeff::Matrix{ComplexF64},
    t::Float64,
    p_snap::AbstractVector{<:Real},
)
    N = size(rho, 1)

    # Insert the propagated populations on the diagonal and the independently evolved initial
    # coherences off diagonal.
    Threads.@threads for j = 1:N
        @inbounds rho[j, j] = ComplexF64(p_snap[j], 0.0)
        @inbounds for i = 1:(j-1)
            rho_ij = rho0[i, j] * exp(coeff[i, j] * t)
            rho[i, j] = rho_ij
            rho[j, i] = conj(rho_ij)
        end
    end

    tr = sum(p_snap)
    # Remove accumulated roundoff from the trace only when it exceeds tolerance.
    abs(tr - 1.0) > 1e-12 && abs(tr) > 0 && (rho ./= tr)
    return nothing
end

"""
The full factorised phonon BR right-hand side into drho:
drho = -i omega .* rho - M_plus rho - rho M_minus
       + sum_a (Pplus_a rho A_a + A_a rho Pminus_a),
dense BLAS multiplies and one workspace buffer only.
"""
@inline function apply_factorized_br_rhs!(
    drho::Matrix{ComplexF64},
    rho::Matrix{ComplexF64},
    ops,
    workspace::BRWorkspace,
)
    # Left and right phonon loss products and the coherent Bohr-frequency phase.
    mul!(drho, ops.M_plus, rho, -1.0, 0.0)
    mul!(drho, rho, ops.M_minus, -1.0, 1.0)
    @. drho += -1im * ops.omega * rho

    # Full nonsecular phonon Redfield: sum the two gain products for each independent bath. The
    # factors retain couplings between different Bohr frequencies.
    @inbounds for a in eachindex(ops.Aops)
        A = ops.Aops[a]
        Pp = ops.Pplus[a]
        Pm = ops.Pminus[a]

        mul!(workspace.tmp1, rho, A)
        mul!(drho, Pp, workspace.tmp1, 1.0, 1.0)

        mul!(workspace.tmp1, rho, Pm)
        mul!(drho, A, workspace.tmp1, 1.0, 1.0)
    end
    return nothing
end

"""
Propagate an SBR population vector under dp/dt = W p with classical RK4.
snap_index maps step -> frame. snapshot_callback(frame, step, p) fires at
every saved step (including step 0 when requested).
"""
function propagate_population!(
    p::Vector{Float64},
    W::Matrix{Float64};
    dt::Float64,
    nt::Int,
    snap_index::Dict{Int,Int} = Dict{Int,Int}(),
    snapshot_callback::Function = (_, _, _) -> nothing,
)
    haskey(snap_index, 0) && snapshot_callback(snap_index[0], 0, p)
    k1 = zeros(Float64, length(p))
    k2 = zeros(Float64, length(p))
    k3 = zeros(Float64, length(p))
    k4 = zeros(Float64, length(p))
    p_tmp = zeros(Float64, length(p))
    for it = 1:nt
        mul!(k1, W, p)
        @. p_tmp = p + 0.5 * dt * k1
        mul!(k2, W, p_tmp)
        @. p_tmp = p + 0.5 * dt * k2
        mul!(k3, W, p_tmp)
        @. p_tmp = p + dt * k3
        mul!(k4, W, p_tmp)
        @. p = p + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        project_population_vector!(p)
        haskey(snap_index, it) && snapshot_callback(snap_index[it], it, p)
    end
    return p
end

end
