"""Bath constructions for the two preparations, in manuscript order.

Sections 1 and 2 couple the same bare molecule to continuum or discretised
phonons. Sections 3 and 4 add incoherent light in the retained vibronic basis
or through the local white-noise response. The generic engines take the
arrays/model methods assembled here and contain no retinal parameters.
"""
module Bath
using LinearAlgebra, Random
using ..TwoStateTwoMode
using ..Settings
include("quantum/src/kernels/PollardFriesner.jl")
include("quantum/src/kernels/Lawson.jl")
include("mash/src/MASH.jl")
include("mash/src/CayleyIntegrator.jl")
using .MASH
import .MASH: evaluate!, refresh!, hemisphere, diab_to_ad, ad_to_diab
import .EventIntegrator: smooth_step!, electronic_half

# Full phonon BR uses the real, one-sided bath correlation for each independent bath. The imaginary
# principal-value shift is omitted. Bplus includes a factor of pi removed once in the Redfield
# factors.



struct ContinuumOhmicBathSpec
    eta::Float64
    omega_c::Float64
    beta::Float64
end

struct ContinuumPhononBathConfig
    xbath::ContinuumOhmicBathSpec
    phibath::ContinuumOhmicBathSpec
end

function make_continuum_phonon_bath_config(;
    eta_x::Float64,
    eta_phi::Float64,
    omega_c_x::Float64,
    omega_c_phi::Float64,
    temperature_K::Float64,
)
    beta=1/(KB_EV_K*temperature_K)
    ContinuumPhononBathConfig(
        ContinuumOhmicBathSpec(eta_x, omega_c_x, beta),
        ContinuumOhmicBathSpec(eta_phi, omega_c_phi, beta),
    )
end

function bath_metadata(config::ContinuumPhononBathConfig)
    x, p=config.xbath, config.phibath
    (
        coupling_operators = ("|S1><S1| x", "|S1><S1| (1-cos(phi))"),
        temperature_K = 1/(KB_EV_K*x.beta),
        beta_bath = x.beta,
        eta_x = x.eta,
        eta_phi = p.eta,
        omega_c_x = x.omega_c,
        omega_c_phi = p.omega_c,
        lambda_reorg_x = x.eta*x.omega_c/pi,
        lambda_reorg_phi = p.eta*p.omega_c/pi,
    )
end

@inline function bose_n_beta(w::Float64, beta::Float64)
    x=beta*w
    # The Bose occupation tends to zero at high transition energy.
    x>500 && return 0.0
    # Use the small-gap thermal limit where subtracting one from the exponential loses precision.
    x<1e-10 && return 1.0/x
    1.0/(exp(x)-1.0)
end

@inline spectral_density_ohmic_exp(w::Float64, spec::ContinuumOhmicBathSpec) =
    spec.eta*w*exp(-w/spec.omega_c)

"""Auxiliary Bplus=pi*J*f_T for target-minus-source gap eps_i-eps_j, in eV.
omega here is the transition energy gap Delta_ij, not a frequency in fs^-1.
Bplus/pi is the real one-sided bath-correlation transform.
"""
@inline function Bplus_element(omega::Float64, spec::ContinuumOhmicBathSpec)
    # At zero gap the Ohmic spectrum and Bose occupation have a finite product.
    omega==0.0 && return pi*spec.eta/spec.beta
    w=abs(omega)
    Jw=spectral_density_ohmic_exp(w, spec)
    n=bose_n_beta(w, spec.beta)
    pi*Jw*(omega>0 ? n : n+1.0)
end

function build_Bplus_matrices(energies::AbstractVector{<:Real}, config::ContinuumPhononBathConfig)
    omega=[Float64(energies[i]-energies[j]) for i in eachindex(energies), j in eachindex(energies)]
    Bx=Float64[
        Bplus_element(omega[i, j], config.xbath) for i in axes(omega, 1), j in axes(omega, 2)
    ]
    Bp=Float64[
        Bplus_element(omega[i, j], config.phibath) for i in axes(omega, 1), j in axes(omega, 2)
    ]
    [Bx, Bp]
end

"""Project |S1><S1| x and |S1><S1| (1-cos(phi)) into the retained eigenbasis."""
function build_eigenbasis_coupling_operators_from_raw(
    psi1::AbstractMatrix{<:Real},
    x::Vector{Float64},
    phi::Vector{Float64},
)
    x_block=repeat(x, inner = length(phi))
    phi_block=repeat(1.0 .- cos.(phi), length(x))
    A_x=Float64.((psi1 .* x_block)'*psi1)
    A_phi=Float64.((psi1 .* phi_block)'*psi1)
    A_x.=0.5 .* (A_x .+ A_x')
    A_phi.=0.5 .* (A_phi .+ A_phi')
    A_x, A_phi
end

"""Two phonon-channel Pollard--Friesner blocks and their secular population generator."""
struct BRFactorCache
    A_x::Matrix{Float64}
    A_phi::Matrix{Float64}
    Bplus_x::Matrix{Float64}
    Bplus_phi::Matrix{Float64}
    Pplus_x::Matrix{Float64}
    Pplus_phi::Matrix{Float64}
    Pminus_x::Matrix{Float64}
    Pminus_phi::Matrix{Float64}
    Lambda_plus_x::Matrix{Float64}
    Lambda_plus_phi::Matrix{Float64}
    Lambda_minus_x::Matrix{Float64}
    Lambda_minus_phi::Matrix{Float64}
    omega_matrix::Matrix{Float64}
    W_rate::Matrix{Float64}
end

# Use the continuum bath strengths, cutoffs and temperature from the shared paper settings.
function continuum_phonon_config(config::StudyConfig)
    p = config.phonon
    return make_continuum_phonon_bath_config(
        eta_x = p.eta_x,
        eta_phi = p.eta_phi,
        omega_c_x = p.omega_c_x,
        omega_c_phi = p.omega_c_phi,
        temperature_K = p.temperature_K,
    )
end

# Store the two full phonon Redfield factors and the SBR directional rates in the retained vibronic
# basis. Save the bath and basis metadata alongside them.
function br_factor_payload(config::StudyConfig, basis::VibronicBasis)
    nd = basis.nx * basis.nphi
    psi1 = @view basis.vectors[(nd+1):2nd, :]
    bath = continuum_phonon_config(config)
    A_x, A_phi = build_eigenbasis_coupling_operators_from_raw(psi1, basis.x, basis.phi)
    Bplus_x, Bplus_phi = build_Bplus_matrices(basis.energies, bath)
    Pplus, Pminus, Lambda_plus, Lambda_minus, omega =
        PollardFriesner.build_factorized_br_ingredients(
            [A_x, A_phi],
            [Bplus_x, Bplus_phi],
            basis.energies,
        )
    W = PollardFriesner.secular_rate_matrix_from_Bplus([A_x, A_phi], [Bplus_x, Bplus_phi])
    # Zero column sums ensure that the phonon population equation conserves total probability.
    maximum(abs, vec(sum(W; dims = 1))) < 1e-12 ||
        error("directional SBR rate matrix failed probability closure")

    metadata = bath_metadata(bath)
    return Dict{String,Any}(
        "schema_version" => Int64[1],
        "Nx" => Int64[basis.nx],
        "Nphi" => Int64[basis.nphi],
        "n_states" => Int64[length(basis.energies)],
        "eps" => basis.energies,
        "A_x" => A_x,
        "A_phi" => A_phi,
        "Bplus_x" => Bplus_x,
        "Bplus_phi" => Bplus_phi,
        "Pplus_x" => Pplus[1],
        "Pplus_phi" => Pplus[2],
        "Pminus_x" => Pminus[1],
        "Pminus_phi" => Pminus[2],
        "Lambda_plus_x" => Lambda_plus[1],
        "Lambda_plus_phi" => Lambda_plus[2],
        "Lambda_minus_x" => Lambda_minus[1],
        "Lambda_minus_phi" => Lambda_minus[2],
        "omega_matrix" => omega,
        "W_rate" => W,
        "secular_rate_convention" =>
            Vector{UInt8}(codeunits("J=(pi/2)sum(c^2/omega*delta); W=2abs2(A)J*f_T; energy units")),
        "coupling_operator_x" => Vector{UInt8}(codeunits(metadata.coupling_operators[1])),
        "coupling_operator_phi" => Vector{UInt8}(codeunits(metadata.coupling_operators[2])),
        "temperature_K" => Float64[metadata.temperature_K],
        "beta_bath_ev_inverse" => Float64[metadata.beta_bath],
        "eta_x" => Float64[metadata.eta_x],
        "eta_phi" => Float64[metadata.eta_phi],
        "omega_c_x" => Float64[metadata.omega_c_x],
        "omega_c_phi" => Float64[metadata.omega_c_phi],
        "lambda_reorg_x" => Float64[metadata.lambda_reorg_x],
        "lambda_reorg_phi" => Float64[metadata.lambda_reorg_phi],
        "column_sum_max_abs" => Float64[maximum(abs, vec(sum(W; dims = 1)))],
    )
end

# Assemble the dense operators for the full nonsecular phonon generator from the saved factors.
function factorized_operators(factors::BRFactorCache)
    return PollardFriesner.factorized_br_operators(
        Aops = [factors.A_x, factors.A_phi],
        Pplus = [factors.Pplus_x, factors.Pplus_phi],
        Pminus = [factors.Pminus_x, factors.Pminus_phi],
        Lambda_plus_ops = [factors.Lambda_plus_x, factors.Lambda_plus_phi],
        Lambda_minus_ops = [factors.Lambda_minus_x, factors.Lambda_minus_phi],
        omega = factors.omega_matrix,
    )
end


"""Independent phonon coupling projections for the fixed operator-action input.
phi_points contains the cis-centred angles, and psi1 is the S1 eigenvector block.
"""
function operator_reference_phonons(psi1, x_points, phi_points)
    Aops = [Matrix(psi1'*(psi1 .* weights)) for weights in (x_points, 1 .- cos.(phi_points))]
    for A in Aops
        A .= (A .+ A')/2
    end
    Aops
end

"""One-sided phonon action on a ket, directly from the oscillator spectrum.

Independent of Bplus and cached Pollard--Friesner blocks. The result is in eV.
The operator-action check divides by hbar to obtain its per-fs increment.
"""
function phonon_action_ket(A, energies, bath, ket)
    result = zeros(ComplexF64, length(ket))
    for j in eachindex(ket), i in eachindex(ket)
        delta = energies[i]-energies[j]
        if iszero(delta)
            # At a vanishing Bohr frequency the thermal Ohmic weight tends to eta/beta.
            gamma = bath.eta/bath.beta
        else
            w = abs(delta)
            n = 1/expm1(bath.beta*w)
            gamma = bath.eta*w*exp(-w/bath.omega_c)*(delta>0 ? n : n+1)
        end
        result[i] += A[i, j]*gamma*ket[j]
    end
    result
end

# MASH represents the two phonon continua by explicit harmonic modes. These forces enter ordinary
# propagation and the crossing calculation; launch.jl samples their thermal Wigner distribution.



"""Read-only 2S2M model with two discretised Ohmic baths.

Coordinate order is (x,phi,x-bath...,phi-bath...). cx/cphi have zeros outside
their own channels. lambda_x/lambda_phi are counterterm coefficients, not
the molecular interstate coupling. Bath frequencies and energies use eV.
Bare model parameters are cached as scalars for the fused force loop. Optical
parameters are consumed only by the white-noise construction in section 4.
"""
struct MolecularBath <: AbstractTwoStateModel
    mass::Vector{Float64}
    omega::Vector{Float64}
    cx::Vector{Float64}
    cphi::Vector{Float64}
    lambda_x::Float64
    lambda_phi::Float64
    beta::Float64
    E0::Float64
    E1::Float64
    W0::Float64
    W1::Float64
    omega_x::Float64
    kappa::Float64
    lambda::Float64
    dipole_debye::Float64
    photon_occupation::Float64
    intensity_scale::Float64
end

"""Build frequencies, couplings and counterterms from the model TOML sections.

Equal increments of capped reorganisation energy discretise each Ohmic
continuum with exponential cutoff. Returns a model without sampling.
"""
function MolecularBath(config)
    # Use the capped reorganisation energy for both the couplings and the counterterm, with the same
    # 1/pi convention as phonon BR.
    c=config["model"]
    b=config["phonon"]
    r=config["radiation"]
    n=b["modes_per_channel"]
    mass=vcat(1/c["inverse_mass_x"], 1/c["inverse_mass_phi"], ones(2n))
    omega=zeros(2+2n)
    cx=zeros(2+2n)
    cphi=zeros(2+2n)
    lambdas=zeros(2)
    for (channel, key) in enumerate(("x", "phi"))
        eta=b["eta_"*key]
        omega_cutoff=b["omega_c_"*key]
        omega_max=b["maximum_"*key]
        fraction=-expm1(-omega_max/omega_cutoff)
        lambdas[channel]=eta*omega_cutoff/pi*fraction
        target=channel==1 ? cx : cphi
        for j = 1:n
            index=2+(channel-1)*n+j
            omega[index]=-omega_cutoff*log1p(-j/n*fraction)
            target[index]=omega[index]*sqrt(2lambdas[channel]/n)
        end
    end
    MolecularBath(
        mass,
        omega,
        cx,
        cphi,
        lambdas...,
        1/(KB_EV_K*b["temperature_K"]),
        c["E0"],
        c["E1"],
        c["W0"],
        c["W1"],
        c["omega_x"],
        c["kappa"],
        c["lambda"],
        r["dipole_debye"],
        r["photon_occupation"],
        r["intensity_scale"],
    )
end

"""Return bath-dressed (k,d) and fill grad_half_gap/grad_coupling in place.

The bath couples only to diabatic S1, hence its shift enters k=(V0-V1)/2
with a minus sign. Harmonic bath springs do not enter this electronic gap.
"""
function evaluate!(grad_half_gap, grad_coupling, m::MolecularBath, q)
    x=q[1]
    sn, cs=sincos(q[2])
    a=1-cs
    sx=0.0
    sp=0.0
    @inbounds @simd for j = 3:length(q)
        sx+=m.cx[j]*q[j]
        sp+=m.cphi[j]*q[j]
        coupling=m.cx[j]*x+m.cphi[j]*a
        grad_half_gap[j]=-0.5coupling
        grad_coupling[j]=0.0
    end
    shift=x*sx+m.lambda_x*x*x+a*sp+m.lambda_phi*a*a
    gx=sx+2m.lambda_x*x
    gp=sn*(sp+2m.lambda_phi*a)
    grad_half_gap[1]=-(m.kappa+gx)/2
    grad_coupling[1]=m.lambda
    grad_half_gap[2]=(m.W0+m.W1)/4*sn-gp/2
    grad_coupling[2]=0.0
    k, d=molecular_terms(m, q)
    (k-shift/2, d)
end

"""Return (F_x,F_phi) on active=+/-1 with bath shifts and counterterms.

sn=sin(phi), a=1-cos(phi), sx/sp are the collective phonon coordinates
sum(c_k*Q_k), and k,d,r describe the bath-dressed electronic Hamiltonian.
Inputs are not mutated.
"""
@inline function molecular_force(m, x, sn, a, sx, sp, k, d, r, active)
    p1=(1-active*k/r)/2
    fx=-m.omega_x*x-p1*(m.kappa+sx+2m.lambda_x*x)-active*d*m.lambda/r
    force_phi=-((1-p1)*m.W0-p1*m.W1)*sn/2-p1*sn*(sp+2m.lambda_phi*a)
    fx, force_phi
end

"""Symmetric electronic--momentum--coordinate--momentum--electronic trial step.

Mutates traj.q, traj.p, traj.spin and its electronic Hamiltonian at native interval dt.
The active surface remains fixed throughout this trial. coeff holds the matching Cayley
factors for harmonic phonon propagation. Does not locate hops or update the
nonadiabatic-coupling buffers.
Bath spring cancellation and the two molecular gradients are evaluated directly.
Full gradients and NAC vectors are still rebuilt by the event handler at hops.
"""
function smooth_step!(traj, m::MolecularBath, dt, active, coeff)
    k0=traj.diabatic_half_gap
    d0=traj.diabatic_coupling
    r0=traj.adiabatic_half_gap
    sd=electronic_half(ad_to_diab(traj.spin, k0, d0), k0, d0, dt)
    x0=traj.q[1]
    phi0=traj.q[2]
    sn0, cs0=sincos(phi0)
    a0=1-cs0
    pop0=(1-active*k0/r0)/2
    cc, qp, pq=coeff
    sx0=0.0
    sp0=0.0
    sx1=0.0
    sp1=0.0
    # Apply the coupling half-kick and harmonic bath evolution, accumulating the collective
    # coordinates at both endpoints.
    @inbounds @simd for j = 3:length(traj.q)
        q0=traj.q[j]
        sx0+=m.cx[j]*q0
        sp0+=m.cphi[j]*q0
        ph=traj.p[j]-dt/2*pop0*(m.cx[j]*x0+m.cphi[j]*a0)
        q1=cc[j]*q0+qp[j]*ph
        traj.q[j]=q1
        traj.p[j]=cc[j]*ph-pq[j]*q0
        sx1+=m.cx[j]*q1
        sp1+=m.cphi[j]*q1
    end
    fx, force_phi=molecular_force(m, x0, sn0, a0, sx0, sp0, k0, d0, r0, active)
    # Between force kicks the molecular coordinates drift freely; only the explicit bath modes have a
    # harmonic split flow.
    pxh=traj.p[1]+dt/2*fx
    pphi_half=traj.p[2]+dt/2*force_phi
    x1=x0+dt*pxh/m.mass[1]
    phi1=phi0+dt*pphi_half/m.mass[2]
    traj.q[1]=x1
    traj.q[2]=phi1
    sn1, cs1=sincos(phi1)
    a1=1-cs1
    k, d=molecular_terms(m, traj.q)
    shift=x1*sx1+m.lambda_x*x1*x1+a1*sp1+m.lambda_phi*a1*a1
    k1=k-shift/2
    r1=hypot(k1, d)
    # At an exactly degenerate endpoint the gap vanishes and the adiabatic electronic rotation is
    # undefined.
    r1>1e-14 || throw(DomainError(r1, "Exact degeneracy: adiabatic basis undefined"))
    pop1=(1-active*k1/r1)/2
    # The second force kick and electronic half-rotation complete the symmetric propagation step.
    fx, force_phi=molecular_force(m, x1, sn1, a1, sx1, sp1, k1, d, r1, active)
    traj.p[1]=pxh+dt/2*fx
    traj.p[2]=pphi_half+dt/2*force_phi
    @inbounds @simd for j = 3:length(traj.p)
        traj.p[j]-=dt/2*pop1*(m.cx[j]*x1+m.cphi[j]*a1)
    end
    sd=electronic_half(sd, k1, d, dt)
    traj.spin=diab_to_ad(sd, k1, d)
    traj.diabatic_half_gap=k1
    traj.diabatic_coupling=d
    traj.adiabatic_half_gap=r1
    nothing
end


# Under incoherent light, PSBR couples transitions from a common ground state and SBR uses them
# independently. Both start from the same physical transition dipoles.

# Restrict phonon coupling to the excited manifold by applying P_e A P_e and rebuilding its products.
# The optical-ground projector is then stationary under phonon dynamics alone.
function excited_manifold_factors(factors::BRFactorCache, ground_index::Int)
    A_x = copy(factors.A_x)
    A_phi = copy(factors.A_phi)
    for A in (A_x, A_phi)
        A[ground_index, :] .= 0.0
        A[:, ground_index] .= 0.0
    end
    Aops = [A_x, A_phi]
    Bplus = [factors.Bplus_x, factors.Bplus_phi]
    # Keep the FC phonon normalisation and the transition energies when restricting the operators to
    # excited states.
    Pplus, Pminus, Lambda_plus, Lambda_minus, _ =
        PollardFriesner.build_factorized_br_ingredients(Aops, Bplus, factors.omega_matrix[:, 1])
    W = PollardFriesner.secular_rate_matrix_from_Bplus(Aops, Bplus)
    return BRFactorCache(
        A_x,
        A_phi,
        factors.Bplus_x,
        factors.Bplus_phi,
        Pplus[1],
        Pplus[2],
        Pminus[1],
        Pminus[2],
        Lambda_plus[1],
        Lambda_plus[2],
        Lambda_minus[1],
        Lambda_minus[2],
        copy(factors.omega_matrix),
        W,
    )
end



"Numerical and physical settings for the retained-eigenbasis radiative bath."
struct RadiativeBathConfig
    dipole_debye::Float64
    photon_occupation::Float64
    intensity_scale::Float64
    ground_index::Int
    dipole_geometry::Symbol
end

"Retained optical transitions, radiative rates, and low-rank jump factors."
struct RadiativeBath
    config::RadiativeBathConfig
    ground_index::Int
    bright_indices::Vector{Int}
    gamma::Vector{Float64}
    pump::Vector{Float64}
    emission_factors::Matrix{Float64}
    pump_factors::Matrix{Float64}
    pump_loss::Float64
    n_bright::Int
end


"Einstein spontaneous-emission rate in inverse hbar/eV time units."
function spontaneous_emission_rate_ev(transition_energy_ev::Float64, transition_mu_debye::Float64)
    # An allowed downward optical transition needs positive energy and nonzero dipole magnitude.
    transition_energy_ev > 0.0 || return 0.0
    transition_mu_debye > 0.0 || return 0.0
    mu_si = transition_mu_debye * DEBYE_C_M
    omega_s = transition_energy_ev * ELEMENTARY_CHARGE_C / HBAR_J_S
    rate_s = omega_s^3 * mu_si^2 / (3.0 * pi * EPS0_SI * HBAR_J_S * SPEED_OF_LIGHT^3)
    return HBAR_EV_S * rate_s
end

# Project the diabatic transition dipole onto the optical ground and each retained eigenstate.
function _transition_overlap(runtime, ground_index::Int, state_index::Int)
    return dot(view(runtime.psi0, :, ground_index), view(runtime.psi1, :, state_index)) +
           dot(view(runtime.psi1, :, ground_index), view(runtime.psi0, :, state_index))
end

# Parallel transition factors form a collective optical jump. SBR needs just the independent Einstein
# rates.
function _build_jump_factors(
    config::RadiativeBathConfig,
    gamma::Vector{Float64},
    transition_mu_debye::Vector{Float64},
)
    nbright = length(gamma)

    if config.dipole_geometry == :parallel
        # Optical PSBR groups all bright transitions from g into one jump in the excited block.
        # Its adjoint gives emission. The two optical directions remain separate.
        factors = zeros(Float64, nbright, 1)
        # Each bright transition contributes one amplitude to the common jump, with magnitude fixed by
        # its rate.
        @inbounds for a = 1:nbright
            mu_a = transition_mu_debye[a]

            # The positive-dipole gauge gives positive bright-state amplitudes. Restore the signed
            # overlap in the stored DVR gauge so rephasing an eigenvector leaves the source invariant.
            factors[a, 1] = sign(mu_a) * sqrt(gamma[a])
        end
        return factors
    else
        # Independent secular transitions require only their scalar rates.
        return zeros(Float64, nbright, 0)
    end
end

# Include every retained transition with nonzero optical dipole. An exactly dark state contributes
# zero; there is no three-peak or strength cutoff.
function _radiative_transitions(runtime, config::RadiativeBathConfig)
    energies = runtime.eps
    ground_energy = energies[config.ground_index]

    candidates = NamedTuple[]
    for i in eachindex(energies)
        i == config.ground_index && continue
        energy = Float64(energies[i] - ground_energy)
        energy > 0.0 || continue
        overlap = Float64(_transition_overlap(runtime, config.ground_index, i))
        mu_i = config.dipole_debye * overlap
        gamma_i = spontaneous_emission_rate_ev(energy, abs(mu_i))
        gamma_i > 0.0 || continue
        push!(candidates, (index = i, transition_mu_debye = mu_i, gamma = gamma_i))
    end
    return candidates
end

"""
Build the SBR/PSBR radiative rate and jump-factor tables for every retained
optical transition with nonzero calculated rate.
"""
function build_radiative_bath(runtime, config::RadiativeBathConfig)

    transitions = _radiative_transitions(runtime, config)

    bright_indices = Int[]
    transition_mu_debye = Float64[]
    gamma = Float64[]

    for c in transitions
        push!(bright_indices, c.index)
        push!(transition_mu_debye, c.transition_mu_debye)
        push!(gamma, c.gamma)
    end

    nbright = length(bright_indices)

    emission_factors = _build_jump_factors(config, gamma, transition_mu_debye)
    pump_scale = sqrt(config.photon_occupation * config.intensity_scale)
    pump_factors = pump_scale .* emission_factors
    pump = (config.photon_occupation * config.intensity_scale) .* gamma
    pump_loss = sum(abs2, pump_factors)

    return RadiativeBath(
        config,
        config.ground_index,
        bright_indices,
        gamma,
        pump,
        emission_factors,
        pump_factors,
        pump_loss,
        nbright,
    )
end

# The geometry flag selects collective PSBR or independent SBR channels for the same molecular
# dipoles.
function radiative_br_bath(config::StudyConfig, basis::VibronicBasis; geometry = :parallel)
    runtime = quantum_runtime(config, basis)
    r = config.radiation
    specification = RadiativeBathConfig(
        r.dipole_debye,
        r.photon_occupation,
        r.intensity_scale,
        r.ground_index,
        geometry,
    )
    return build_radiative_bath(runtime, specification)
end

"Radiative bath settings and rate summaries for logs and saved NPZ metadata."
function radiative_metadata(bath::RadiativeBath)
    return (
        n_bright = bath.n_bright,
        radiative_dipole_geometry = String(bath.config.dipole_geometry),
        radiative_pump_rate_sum = sum(bath.pump),
        radiative_gamma_rate_sum = sum(bath.gamma),
    )
end

"Scratch vectors for the dense radiative right-hand side."
struct RadiativeWorkspace
    tmp_all::Vector{ComplexF64}
    tmp_bright::Vector{ComplexF64}
end

RadiativeWorkspace(N::Int, n_bright::Int) =
    RadiativeWorkspace(zeros(ComplexF64, N), zeros(ComplexF64, max(1, n_bright)))

"""
Add radiative pumping and emission rates to an SBR population matrix.
"""
function add_radiative_rates!(W::AbstractMatrix{Float64}, bath)
    bath.n_bright == 0 && return W
    g = bath.ground_index
    # Add upward and downward Einstein rates between the optical ground and each retained bright
    # state.
    @inbounds for a = 1:bath.n_bright
        i = bath.bright_indices[a]
        pump_i = bath.pump[a]
        emission_i = bath.gamma[a] + pump_i
        W[i, g] += pump_i
        W[g, g] -= pump_i
        W[g, i] += emission_i
        W[i, i] -= emission_i
    end
    return W
end

# Inject the optical ground population into the excited block through L rho L†.
function _add_source_from_factors!(
    drho::Matrix{ComplexF64},
    rho_gg::ComplexF64,
    bright_indices::Vector{Int},
    factors::Matrix{Float64},
)
    nbright = length(bright_indices)
    nrank = size(factors, 2)
    # This is the partial-secular optical absorption term: keep a != b as well as a == b within the
    # excited block. Each worker writes one bright-state column.
    @inbounds for r = 1:nrank
        Threads.@threads for b = 1:nbright
            vb = factors[b, r]
            vb == 0.0 && continue
            ib = bright_indices[b]
            for a = 1:nbright
                va = factors[a, r]
                va == 0.0 && continue
                ia = bright_indices[a]
                # For ia != ib this is the population-to-coherence optical source retained in PSBR.
                drho[ia, ib] += va * vb * rho_gg
            end
        end
    end
    return nothing
end

# Emission carries the excited population and the retained interference terms back to the optical
# ground.
function _add_ground_source_from_factors!(
    drho::Matrix{ComplexF64},
    rho::Matrix{ComplexF64},
    ground_index::Int,
    bright_indices::Vector{Int},
    factors::Matrix{Float64},
    workspace::RadiativeWorkspace,
)
    nbright = length(bright_indices)
    nrank = size(factors, 2)
    # Contract the excited density with the emission amplitudes, including off-diagonal bright-state
    # coherences.
    @inbounds for r = 1:nrank
        Threads.@threads for a = 1:nbright
            ia = bright_indices[a]
            acc = 0.0 + 0.0im
            for b = 1:nbright
                acc += rho[ia, bright_indices[b]] * factors[b, r]
            end
            workspace.tmp_bright[a] = acc
        end

        gain = 0.0 + 0.0im
        for a = 1:nbright
            gain += factors[a, r] * workspace.tmp_bright[a]
        end
        drho[ground_index, ground_index] += gain
    end
    return nothing
end

# Remove excited-manifold weight through the anticommutator for this set of optical jumps.
function _subtract_bright_anticommutator!(
    drho::Matrix{ComplexF64},
    rho::Matrix{ComplexF64},
    bright_indices::Vector{Int},
    factors::Matrix{Float64},
    workspace::RadiativeWorkspace,
)
    nbright = length(bright_indices)
    nrank = size(factors, 2)
    N = size(rho, 1)

    # Apply each bright factor from the left and right across the retained basis.
    @inbounds for r = 1:nrank
        Threads.@threads for j = 1:N
            acc = 0.0 + 0.0im
            for b = 1:nbright
                acc += factors[b, r] * rho[bright_indices[b], j]
            end
            workspace.tmp_all[j] = acc
        end
        Threads.@threads for a = 1:nbright
            va = factors[a, r]
            va == 0.0 && continue
            ia = bright_indices[a]
            for j = 1:N
                drho[ia, j] -= 0.5 * va * workspace.tmp_all[j]
            end
        end

        Threads.@threads for i = 1:N
            acc = 0.0 + 0.0im
            for b = 1:nbright
                acc += rho[i, bright_indices[b]] * factors[b, r]
            end
            workspace.tmp_all[i] = acc
        end
        Threads.@threads for b = 1:nbright
            vb = factors[b, r]
            vb == 0.0 && continue
            ib = bright_indices[b]
            for i = 1:N
                drho[i, ib] -= 0.5 * workspace.tmp_all[i] * vb
            end
        end
    end
    return nothing
end

"""
Add this optical bath's Lindblad terms (absorption, stimulated and spontaneous
emission) to the density derivative. The radiation driver calls this after the
generic BR right-hand side. BR propagation itself requires no optical bath.
"""
function apply_radiative_rhs!(
    drho::Matrix{ComplexF64},
    rho::Matrix{ComplexF64},
    bath,
    workspace::RadiativeWorkspace,
)
    bath.n_bright == 0 && return nothing

    g = bath.ground_index
    pump_loss = bath.pump_loss
    if pump_loss > 0.0
        # Partial-secular absorption creates off-diagonal source elements p_ij sqrt(r_i r_j) rho_gg
        # for transitions sharing the ground state.
        _add_source_from_factors!(drho, rho[g, g], bath.bright_indices, bath.pump_factors)
        # The absorption anticommutator depletes the ground state and supplies the matching loss on
        # its coherences.
        @inbounds for j = 1:size(rho, 2)
            drho[g, j] -= 0.5 * pump_loss * rho[g, j]
        end
        @inbounds for i = 1:size(rho, 1)
            drho[i, g] -= 0.5 * pump_loss * rho[i, g]
        end

        # Stimulated emission uses the same thermal rate factors as absorption, with population
        # returned to the ground state.
        _add_ground_source_from_factors!(
            drho,
            rho,
            g,
            bath.bright_indices,
            bath.pump_factors,
            workspace,
        )
        _subtract_bright_anticommutator!(
            drho,
            rho,
            bath.bright_indices,
            bath.pump_factors,
            workspace,
        )
    end

    # Spontaneous emission uses vacuum Einstein amplitudes sqrt(gamma_i), including their cross terms.
    _add_ground_source_from_factors!(
        drho,
        rho,
        g,
        bath.bright_indices,
        bath.emission_factors,
        workspace,
    )
    _subtract_bright_anticommutator!(
        drho,
        rho,
        bath.bright_indices,
        bath.emission_factors,
        workspace,
    )
    return nothing
end


# MASH averages the classical Gaussian white-noise field analytically. To first order in intensity the
# midpoint insertion supplies signed gain and loss on one subsequent path. Figure 5 integrates its
# initial spin weights analytically.

"""Local excitation rate k_rad(R), in fs^-1.

The reflection approximation uses the bare molecular gap and transition
amplitude, not the bath-dressed gap or a global vibronic transition.
"""
function radiation_rate(m, q)
    k, d=molecular_terms(m, q)
    r=hypot(k, d)
    gap=2r
    # At a zero gap the local Einstein rate tends to zero.
    r==0 && return 0.0
    angular=gap*ELEMENTARY_CHARGE_C/HBAR_J_S
    mu=m.dipole_debye*DEBYE_C_M
    A=angular^3*mu^2/(3pi*EPS0_SI*HBAR_J_S*SPEED_OF_LIGHT^3)
    m.intensity_scale*m.photon_occupation*(k/r)^2*A*1e-15
end

"""Paired gain/loss insertion for the local first-order weak-light response.

Return (gain_w_pop,gain_w_coh,loss_w_pop,loss_w_coh) for a new auxiliary spin.
The bare molecular transition operator A_+- gives gain A_+-*R_-*A_+- and
loss R_-. Rotate both into the bath-dressed basis before assigning their
preparation-dependent weights. Both contributions follow the same subsequent
spin and nuclear trajectory. Neither traj nor newspin is changed here.
The caller supplies T*k_rad(R_s).
"""
function source_weights(traj, m, w_pop, w_coh, newspin)
    r00, r11, re01, im01=formal_components(traj, w_pop, w_coh)
    b=(2re01, -2im01, r00-r11)
    k, d=molecular_terms(m, traj.q)
    r=hypot(k, d)
    axis=(k/r, 0.0, -d/r)
    ab=axis[1]*b[1]+axis[3]*b[3]
    gain=(2axis[1]*ab-b[1], -b[2], 2axis[3]*ab-b[3])
    gain_w_pop, gain_w_coh=initial_weights(
        newspin,
        diab_to_ad(gain, traj.diabatic_half_gap, traj.diabatic_coupling);
        trace = w_pop,
    )
    loss_w_pop, loss_w_coh=initial_weights(
        newspin,
        diab_to_ad(b, traj.diabatic_half_gap, traj.diabatic_coupling);
        trace = w_pop,
    )
    (gain_w_pop, gain_w_coh, loss_w_pop, loss_w_coh)
end

function figure3_polynomial_product(a, b)
    result = Dict{Tuple{Int,Int},Float64}()
    for ((p, m), x) in a, ((q, n), y) in b
        key = (p+q, m+n)
        result[key] = get(result, key, 0.0)+x*y
    end
    result
end

"""Coefficients of k(R)^3 and k(R)^2 d(R), where H_el=k sigma_z+d sigma_x."""
function figure3_source_polynomials(model)
    w = (model["W0"]+model["W1"])/4
    k = Dict(
        (0, 0)=>(model["E0"]-model["E1"])/2+w,
        (0, 1)=>-w/2,
        (0, -1)=>-w/2,
        (1, 0)=>-model["kappa"]/2,
    )
    k2 = figure3_polynomial_product(k, k)
    figure3_polynomial_product(k2, k), figure3_polynomial_product(k2, Dict((1, 0)=>model["lambda"]))
end

"""Einstein prefactor: rate*(P_plus-P_minus)=C*k^2*(k sigma_z+d sigma_x)."""
function figure3_source_prefactor(r)
    # The local gap is 2r, with r²=k²+d². Combining the cubic Einstein rate, dipole factor and
    # adiabatic projectors leaves C k²(k sigma_z+d sigma_x) in inverse femtoseconds.
    mu = r["dipole_debye"]*DEBYE_C_M
    8r["intensity_scale"] * r["photon_occupation"] * mu^2 * (ELEMENTARY_CHARGE_C/HBAR_J_S)^3 /
    (3pi*EPS0_SI*HBAR_J_S*SPEED_OF_LIGHT^3)*1e-15
end

"""Weyl midpoint monomials expressed as outer products of primitive kets."""
function figure3_add_midpoint!(C, polynomial, lookup, left, right, scale)
    # Expand the midpoint powers and torsional Fourier factors into left and right kets. Conjugating
    # the right ket reverses m. The k³ and k²d terms need only p+|m|<=3 in the cis-centred harmonic
    # packet.
    for ((p, m), value) in polynomial, j = 0:p
        a, b = lookup[(left, j, m)], lookup[(right, p-j, -m)]
        C[a, b] += scale*value*binomial(p, j)/2.0^p
    end
    C
end

"""Return primitive-ket coefficients for the independent MASH source per fs.
Exact initial/insertion spin averages give the local gain-minus-loss kernel.
No trajectory propagation, spin sampling or stored MASH operator is used here.
"""
function figure3_mannouch_source(data, configuration)
    # Analytically average the same MASH preparation weights over the sphere. Report any trace
    # residual after finite projection without renormalising the source.
    names = split(String(copy(data["ket_names"])), '\n')
    C = zeros(ComplexF64, length(names), length(names))
    lookup = Dict(
        (s, p, m)=>i for (i, name) in enumerate(names) for s = 0:1 for
        (p, m) in zip(data["mash_powers"], data["mash_harmonics"]) if name == "mash_$(s)_$(p)_$(m)"
    )
    diagonal, offdiagonal = figure3_source_polynomials(configuration["model"])
    scale = figure3_source_prefactor(configuration["radiation"])
    figure3_add_midpoint!(C, diagonal, lookup, 0, 0, scale)
    figure3_add_midpoint!(C, diagonal, lookup, 1, 1, -scale)
    figure3_add_midpoint!(C, offdiagonal, lookup, 0, 1, scale)
    figure3_add_midpoint!(C, offdiagonal, lookup, 1, 0, scale)
    C
end


export BRFactorCache,
    br_factor_payload,
    continuum_phonon_config,
    factorized_operators,
    excited_manifold_factors,
    radiative_br_bath,
    radiative_metadata,
    MolecularBath,
    radiation_rate,
    source_weights,
    figure3_mannouch_source,
    operator_reference_phonons,
    phonon_action_ket
end
