"""Franck–Condon relaxation (BR, SBR, MASH) and incoherent excitation (PSBR, SBR, MASH).

Quantum launches return a density matrix and its diagonal in the retained vibronic
basis. MASH launches fill a trajectory and return its population/coherence
weights. Nuclear coordinates are x and phi, with the phonon coordinates after
them. Molecular energies are in eV and the propagation uses hbar = 1.
"""
module Launch
using LinearAlgebra, Random
using ..TwoStateTwoMode:
    TwoStateTwoModeParams, VibronicBasis, quantum_runtime, wrapped_phi
using ..Settings: StudyConfig
using ..Bath: MolecularBath
using ..Bath.MASH: sample_spin, refresh!, diab_to_ad, initial_weights

export fc_initial_density,
    ground_initial_density, fc_launch_mash!, radiative_launch_mash!, sample_launch!

# Launch FC relaxation on diabatic S1 by projecting the Gaussian packet into the retained basis.

"FC vacuum widths: dimensionless x and the harmonic expansion of the S0 torsion."
function franck_condon_widths(params::TwoStateTwoModeParams)
    omega_phi = sqrt(params.W0 / (2params.mass_phi))
    (sigma_qx = sqrt(0.5), sigma_qphi = sqrt(1 / (2params.mass_phi*omega_phi)))
end

function fc_launch_br(runtime)
    widths = franck_condon_widths(runtime.params)
    x_amp = @. exp(-(runtime.x^2) / (4.0 * widths.sigma_qx^2))
    phi_signed = wrapped_phi.(runtime.phi)
    phi_amp = @. exp(-(phi_signed^2) / (4.0 * widths.sigma_qphi^2))
    packet_2d = x_amp .* transpose(phi_amp)
    packet = vec(permutedims(packet_2d, (2, 1)))
    norm_packet = norm(packet)
    # A Gaussian with zero numerical weight on the grid cannot define an initial state.
    norm_packet > 0 || error("Constructed Franck-Condon packet has zero norm.")
    packet ./= norm_packet
    c = ComplexF64.(vec(transpose(packet) * runtime.psi1))
    norm_c = sqrt(sum(abs2, c))
    # Check that the retained basis contains some of the projected packet before normalising it.
    norm_c > 0 || error("Franck-Condon launch projects to zero in the retained eigenbasis.")
    c ./= norm_c
    return (; rho = c*c', p = abs2.(c), c)
end

"Return the normalised FC density and populations in the retained vibronic basis."
function fc_initial_density(config::StudyConfig, basis::VibronicBasis)
    runtime = quantum_runtime(config, basis)
    return fc_launch_br(runtime)
end

# Sample the initial FC nuclear Wigner packet and its diabatic S1 electronic preparation.

"""Fill traj with an FC sample and return (w_pop,w_coh), advancing rng.

The molecular Gaussian has minimum-uncertainty coordinate/momentum widths.
Phonons and the auxiliary spin are sampled below. The electronic S1 projector
is recovered by averaging the preparation-weighted estimators over the spins,
not by treating each sampled spin as the prepared electronic state.
"""
function fc_launch_mash!(traj, m::MolecularBath, rng)
    g = ground_widths(m)
    traj.q[1] = randn(rng)*sqrt(0.5)
    traj.p[1] = randn(rng)*sqrt(0.5)
    traj.q[2] = randn(rng)*g.qphi
    traj.p[2] = randn(rng)*g.pphi
    sample_bath_and_spin!(traj, m, rng)
    bloch = diab_to_ad((0.0, 0.0, -1.0), traj.diabatic_half_gap, traj.diabatic_coupling)
    initial_weights(traj.spin, bloch)
end

# PSBR and SBR start from the same coupled vibronic ground eigenstate under irradiation.

"""Return the optical-ground projector |g><g| and its diagonal populations.

This coupled vibronic eigenstate is not pure diabatic S0. bath.jl separately
removes its row and column from the phonon coupling operators, making this
reference stationary without light. scripts/run_quantum.jl subtracts the ground
reference for response maps and projects it out for excited-state conditioning.
"""
function ground_initial_density(basis::VibronicBasis, ground_index::Int = 1)
    nstates = length(basis.energies)

    rho = zeros(ComplexF64, nstates, nstates)
    rho[ground_index, ground_index] = 1.0
    populations = zeros(Float64, nstates)
    populations[ground_index] = 1.0
    return (; rho, p = populations, c = copy(populations))
end

# For radiative MASH, sample the harmonic vacuum on the lower surface before applying the optical
# source.

"""Coordinate/momentum vacuum widths from the bare lower-surface cis Hessian.

This analytic preparation is DVR independent. Its x width differs from FC,
while the harmonic torsional widths coincide.
"""
function ground_widths(m)
    # Use the lower-surface radiation width. The electronic preparation below includes both baths.
    gap=m.E1-m.E0
    kx=m.omega_x-2m.lambda^2/gap
    kphi=m.W0/2
    wx=sqrt(kx/m.mass[1])
    wp=sqrt(kphi/m.mass[2])
    (
        qx = sqrt(1/(2m.mass[1]*wx)),
        px = sqrt(m.mass[1]*wx/2),
        qphi = sqrt(1/(2m.mass[2]*wp)),
        pphi = sqrt(m.mass[2]*wp/2),
    )
end

# Mannouch and Kelly, SI Eq. (S4b). The launch has Bloch vector (sqrt(1-ΔP²), 0, -ΔP) in the adiabatic
# basis. S_z selects the active surface in the basis of the full Hamiltonian, phonons included, so the
# vector is defined there and needs no rotation.
@inline radiative_bloch(m) = (sqrt(1-m.mash_delta_p^2), 0.0, -m.mash_delta_p)

"""Fill traj with a radiative sample and return (w_pop,w_coh), advancing rng.

Harmonic molecular coordinates and thermal phonons are drawn independently. The electronic state is
defined in the adiabatic basis of the complete draw, the basis in which S_z selects the surface.
The paper uses ΔP=1, the lower state. By SI Eq. (S14) every upper start then has zero weight.
Other values introduce an upper population before illumination.
The harmonic Wigner preparation approximates the coupled vibronic ground state used by PSBR and SBR.
The later paired optical gain/loss insertion is Bath.source_weights in bath.jl,
called at the sampled source midpoint by scripts/mash_collect.jl.
"""
function radiative_launch_mash!(traj, m::MolecularBath, rng)
    g = ground_widths(m)
    traj.q[1] = randn(rng)*g.qx
    traj.p[1] = randn(rng)*g.px
    traj.q[2] = randn(rng)*g.qphi
    traj.p[2] = randn(rng)*g.pphi
    sample_bath_and_spin!(traj, m, rng)
    initial_weights(traj.spin, radiative_bloch(m))
end

# Both preparations draw the nuclear and auxiliary variables in a fixed order for reproducible
# trajectories.

"""Sample thermal phonon Wigner coordinates/momenta and a uniform spin.
Refresh the electronic Hamiltonian, its gradients and the NAC vector in traj.
"""
function sample_bath_and_spin!(traj, m::MolecularBath, rng)
    @inbounds for j = 3:length(traj.q)
        thermal=0.5/tanh(m.beta*m.omega[j]/2)
        traj.q[j]=randn(rng)*sqrt(thermal/m.omega[j])
        traj.p[j]=randn(rng)*sqrt(thermal*m.omega[j])
    end
    traj.spin=sample_spin(rng)
    refresh!(traj, m)
    nothing
end

"Fill a :fc or :rad trajectory and return its preparation weights for the driver."
function sample_launch!(traj, m::MolecularBath, rng, kind)
    kind == :fc ? fc_launch_mash!(traj, m, rng) : radiative_launch_mash!(traj, m, rng)
end

end
