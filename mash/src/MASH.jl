"""Two-state mapping approach to surface hopping (MASH).

Nuclear momenta (not velocities) and energies use hbar=1, with eV energies.
`spin` is the auxiliary unit Bloch vector in the local adiabatic basis (+,-).
Sz>0 selects the upper surface. The signed electronic kernel is built from
preparation-dependent weights, not from a pure-state projector for each spin.
"""
module MASH

using LinearAlgebra, Random

export AbstractTwoStateModel, evaluate!, Workspace, sample_spin, initial_weights, rescale!

abstract type AbstractTwoStateModel end

"""Fill grad_half_gap/grad_coupling and return the half-gap k and coupling d.

The model supplies a mass vector and evaluates its real two-state Hamiltonian
at q. Both gradient buffers span all nuclear coordinates, including explicit
bath coordinates when present. The scalar mean potential enters the nuclear
force in the model's smooth_step! method, not the spin rotation.
"""
function evaluate! end

"""Mutable state of one trajectory, reused for successive independent launches.

q/p contain the complete molecular and phonon coordinates/momenta X/p.
diabatic_half_gap is (V00-V11)/2 and diabatic_coupling is V01, evaluated at q.
adiabatic_half_gap is their norm, half the instantaneous adiabatic energy gap.
nac stores the nonadiabatic coupling vector.
Gradients and nac are refreshed when a hop needs them, not at every
smooth step. No trajectory history or ensemble statistics are stored here.
"""
mutable struct Workspace
    q::Vector{Float64}
    p::Vector{Float64}
    spin::NTuple{3,Float64}
    grad_half_gap::Vector{Float64}
    grad_coupling::Vector{Float64}
    nac::Vector{Float64}
    diabatic_half_gap::Float64
    diabatic_coupling::Float64
    adiabatic_half_gap::Float64
end

"Allocate state and derivative buffers with the length of model.mass."
function Workspace(model::AbstractTwoStateModel)
    n = length(model.mass)
    Workspace(zeros(n), zeros(n), (0.0, 0.0, 1.0), zeros(n), zeros(n), zeros(n), 0.0, 0.0, 0.0)
end

@inline hemisphere(z) = z >= 0 ? 1.0 : -1.0

"Rotate an auxiliary spin to the fixed diabatic basis with H-Vbar*I=k*sigma_z+d*sigma_x."
@inline function ad_to_diab(s, k, d)
    r=hypot(k, d)
    c=k/r
    sn=d/r
    (c*s[1]+sn*s[3], s[2], -sn*s[1]+c*s[3])
end
"Inverse electronic rotation, returning a new spin tuple without mutating s."
@inline function diab_to_ad(s, k, d)
    r=hypot(k, d)
    c=k/r
    sn=d/r
    (c*s[1]-sn*s[3], s[2], sn*s[1]+c*s[3])
end

"""Update the electronic Hamiltonian, gradients and NAC at traj.q in place.

Does not advance q, p or spin. The chosen NAC sign is used consistently by
the crossing-direction test. Its sign does not affect momentum rescaling.
"""
function refresh!(traj::Workspace, model::AbstractTwoStateModel)
    traj.diabatic_half_gap, traj.diabatic_coupling =
        evaluate!(traj.grad_half_gap, traj.grad_coupling, model, traj.q)
    traj.adiabatic_half_gap = hypot(traj.diabatic_half_gap, traj.diabatic_coupling)
    # The adiabatic rotation and NAC divide by the gap. At degeneracy the
    # representation is undefined, so continuing would generate invalid hops.
    traj.adiabatic_half_gap > 1e-14 ||
        throw(DomainError(traj.adiabatic_half_gap, "Exact degeneracy: adiabatic basis undefined"))
    @inbounds @simd for j in eachindex(traj.q)
        traj.nac[j] =
            (
                traj.diabatic_coupling*traj.grad_half_gap[j] -
                traj.diabatic_half_gap*traj.grad_coupling[j]
            )/(2*traj.adiabatic_half_gap^2)
    end
    nothing
end

"Sample an auxiliary unit Bloch vector with measure dOmega/(4pi), advancing rng."
function sample_spin(rng)
    z = 2rand(rng)-1
    phi = 2pi*rand(rng)
    r = sqrt(1-z*z)
    (r*cos(phi), r*sin(phi), z)
end

"""Return preparation-dependent population and coherence weights (w_pop,w_coh).

a is the input electronic operator's adiabatic Bloch vector and trace its tau,
so rho_el,0^ad=(tau*I+a.sigma)/2. s is sampled uniformly on the unit sphere.
The factor 2 converts the published dOmega/(2pi) measure to the probability
measure dOmega/(4pi). These signed weights stay fixed between source insertions.
"""
@inline function initial_weights(s, a; trace = 1.0)
    # Mannouch and Richardson, JCP 158, 104101 (2023), doi:10.1063/5.0139734:
    # Implements the preparation-dependent population and coherence weights.
    # Their uniform-spin average recovers the input electronic operator.
    coherence = a[1]*s[1]+a[2]*s[2]
    population = trace+a[3]*hemisphere(s[3])
    return 2*(abs(s[3])*population+coherence), 2population+3coherence
end

"""Change p along the mass-weighted NAC and return whether the hop is allowed.

Inputs are nuclear momenta p, derivative coupling nac, masses and the energy
gap_change=E_new-E_old. Only p is mutated. Insufficient parallel kinetic
energy gives a frustrated hop, reversing only that momentum component.
"""
function rescale!(p, nac, mass, gap_change)
    d2 = 0.0
    pd = 0.0
    @inbounds @simd for j in eachindex(p)
        d2 += nac[j]^2/mass[j]
        pd += p[j]*nac[j]/mass[j]
    end
    # A zero NAC has no rescaling direction. Dividing by its norm would corrupt p.
    d2 > 0 || throw(DomainError(d2, "Hop without nonadiabatic coupling"))
    parallel = pd/sqrt(d2)
    target2 = parallel^2-2gap_change
    # Insufficient parallel kinetic energy means reflection, not an imaginary
    # outgoing momentum. This is the two-state MASH frustrated-hop rule.
    allowed = target2 >= 0
    newparallel = allowed ? copysign(sqrt(target2), parallel) : -parallel
    change = (newparallel-parallel)/sqrt(d2)
    @inbounds @simd for j in eachindex(p)
        p[j] += change*nac[j]
    end
    allowed
end


"""Return (rho00,rho11,Re rho01,Im rho01) of the fixed-diabatic kernel R_M.

Implements the electronic inverse-Wigner estimator without allocating a 2x2 matrix.
w_pop weights the adiabatic population estimator, w_coh the transverse spin.
The returned kernel has trace w_pop, need not be positive, and leaves traj unchanged.
"""
@inline function formal_components(traj, w_pop, w_coh)
    c=traj.diabatic_half_gap/traj.adiabatic_half_gap
    s=traj.diabatic_coupling/traj.adiabatic_half_gap
    bz=c*w_pop*hemisphere(traj.spin[3])-s*w_coh*traj.spin[1]
    bx=s*w_pop*hemisphere(traj.spin[3])+c*w_coh*traj.spin[1]
    by=w_coh*traj.spin[2]
    ((w_pop+bz)/2, (w_pop-bz)/2, bx/2, -by/2)
end


export formal_components
end
