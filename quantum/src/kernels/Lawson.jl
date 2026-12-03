"""
Fourth-order Lawson scheme in the retained vibronic eigenbasis.
The caller supplies the complete Schrodinger-picture rhs!(drho,rho).
dissipative_rhs! removes its Hamiltonian commutator internally. Elementwise
phases handle that term analytically, while reusable buffers hold the four
RK4 stages of the remainder. Here omega contains
energy gaps in eV and dt is in hbar/eV units. Exact coherent phases do not
remove timestep error in the dissipative remainder.
"""
module LawsonDriver

using LinearAlgebra

import ..PollardFriesner

export propagate_density_matrix_lawson!

# Reuse the four density-matrix slope buffers for one fourth-order Lawson step.
struct LawsonWorkspace
    k1::Matrix{ComplexF64}
    k2::Matrix{ComplexF64}
    k3::Matrix{ComplexF64}
    k4::Matrix{ComplexF64}
    stage::Matrix{ComplexF64}
    rhs::Matrix{ComplexF64}
end

function LawsonWorkspace(n::Int)
    arrays = [zeros(ComplexF64, n, n) for _ = 1:6]
    return LawsonWorkspace(arrays...)
end

@inline function dissipative_rhs!(destination, rho, rhs!, omega)
    rhs!(destination, rho)
    # Subtract the Hamiltonian commutator from the supplied right-hand side here. The Lawson phase
    # factors already propagate it exactly.
    @. destination += 1im * omega * rho
    return nothing
end

"""
Propagate a density matrix with the fourth-order Lawson scheme: the diagonal
energy-basis commutator exactly, the complete dissipative remainder at the
four classical stage times. `rhs!(drho, rho)` is the full production
right-hand side (its own -i omega .* rho term is removed internally).
`snap_index` maps step -> frame for `snapshot_callback(frame, step, rho)`.
Each completed step is Hermitised and trace-normalised, not PSD-projected.
"""
function propagate_density_matrix_lawson!(
    rho::Matrix{ComplexF64},
    rhs!::Function,
    omega::Matrix{Float64};
    dt::Float64,
    nt::Int,
    snap_index::Dict{Int,Int} = Dict{Int,Int}(),
    snapshot_callback::Function = (_, _, _) -> nothing,
)

    work = LawsonWorkspace(size(rho, 1))
    phase_half = @. exp(-0.5im * omega * dt)
    phase_full = @. exp(-1im * omega * dt)

    haskey(snap_index, 0) && snapshot_callback(snap_index[0], 0, rho)

    for step = 1:nt
        dissipative_rhs!(work.k1, rho, rhs!, omega)

        @. work.stage = phase_half * (rho + 0.5 * dt * work.k1)
        dissipative_rhs!(work.rhs, work.stage, rhs!, omega)
        @. work.k2 = conj(phase_half) * work.rhs

        @. work.stage = phase_half * (rho + 0.5 * dt * work.k2)
        dissipative_rhs!(work.rhs, work.stage, rhs!, omega)
        @. work.k3 = conj(phase_half) * work.rhs

        @. work.stage = phase_full * (rho + dt * work.k3)
        dissipative_rhs!(work.rhs, work.stage, rhs!, omega)
        @. work.k4 = conj(phase_full) * work.rhs

        @. rho =
            phase_full * (rho + (dt / 6.0) * (work.k1 + 2.0 * work.k2 + 2.0 * work.k3 + work.k4))
        PollardFriesner.project_density_matrix!(rho)
        haskey(snap_index, step) && snapshot_callback(snap_index[step], step, rho)
    end
    return rho
end

end
