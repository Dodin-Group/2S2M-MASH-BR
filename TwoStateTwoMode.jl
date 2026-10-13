"""Bare two-state, two-mode retinal model and its DVR basis.

No bath is built here. The quantum and trajectory routes share these model
definitions. bath.jl supplies their different environmental representations
and launch.jl defines the dynamics preparations.
Coordinates are x and phi, energies are eV, and phi is stored fastest on grids.
"""
module TwoStateTwoMode
using LinearAlgebra, SparseArrays, Statistics
using ..Settings
include("quantum/src/Basis.jl")
using .Basis

"""Two-state, two-mode (2S2M) retinal potential in eV, with hbar = 1."""
struct TwoStateTwoModeParams
    E0::Float64
    E1::Float64
    W0::Float64
    W1::Float64
    omega_x::Float64
    kappa::Float64
    lambda::Float64
    mass_x::Float64
    mass_phi::Float64
    phi_lo::Float64
    phi_hi::Float64
end

@inline function diabatic_potential(params, x, phi)
    v11 = params.E0 + 0.5 * params.W0 * (1.0 - cos(phi)) + 0.5 * params.omega_x * x^2
    v22 =
        params.E1 - 0.5 * params.W1 * (1.0 - cos(phi)) +
        0.5 * params.omega_x * x^2 +
        params.kappa * x
    v12 = params.lambda * x
    (v11, v12, v22)
end

function diabatic_terms(params::TwoStateTwoModeParams, q::Vector{Float64})
    phi = params.phi_lo + mod(q[2]-params.phi_lo, params.phi_hi-params.phi_lo)
    diabatic_potential(params, q[1], phi)
end

include("quantum/src/kernels/DVRCore.jl")

"Flat grid index of (ix, ip) in the phi-fastest storage order."
idx(ix, ip, Nphi) = (ix - 1) * Nphi + ip

"""
Build the full 2S2M vibronic Hamiltonian with sinc DVR on x and periodic
Fourier DVR on phi, on an Nx x Nphi grid. Returns a
named tuple with the grids, kinetic matrices, sampled diabatic potential
Vdia, and the sparse H (dimension 2 * Nx * Nphi).
"""
function build_hamiltonian_2S2M(; Nx::Int, Nphi::Int, x_range, params::TwoStateTwoModeParams)
    x, dx = DVRCore.linear_grid(x_range[1], x_range[2], Nx)
    phi, dphi, period = DVRCore.periodic_grid(params.phi_lo, params.phi_hi, Nphi)

    Nd = Nx * Nphi
    # dimensionless tuning mode has 1/(2m) = omega_x/2 (Hahn-Stock). The
    # torsion uses its physical inverse mass
    Tx = DVRCore.KE_sinc(Nx, dx, 0.5 * params.omega_x)
    Tphi = DVRCore.KE_fourier_periodic(Nphi, period, 0.5 / params.mass_phi)
    Tnuc = DVRCore.kron_sum([Tx, Tphi])

    Vdia = zeros(Float64, 2, 2, Nd)
    q = zeros(Float64, 2)
    # @inbounds: ix/ip run inside the grid dimensions, idx maps them into 1:Nd
    @inbounds for ix = 1:Nx, ip = 1:Nphi
        a = idx(ix, ip, Nphi)
        q[1] = x[ix]
        q[2] = phi[ip]
        v00, v01, v11 = diabatic_terms(params, q)
        Vdia[1, 1, a] = v00
        Vdia[1, 2, a] = v01
        Vdia[2, 1, a] = v01
        Vdia[2, 2, a] = v11
    end

    H = DVRCore.assemble_diabatic_hamiltonian(Tnuc, Vdia)
    return (; Nx, Nphi, Nd, x, phi, dx, dphi, Tx, Tphi, Tnuc, Vdia, H, params)
end

function model_params(config::StudyConfig)
    p = config.model
    TwoStateTwoModeParams(
        p.E0,
        p.E1,
        p.W0,
        p.W1,
        p.omega_x,
        p.kappa,
        p.lambda,
        1 / p.inverse_mass_x,
        1 / p.inverse_mass_phi,
        config.grid.phi_lo,
        config.grid.phi_hi,
    )
end

"Return bare molecular (diagonal half-gap, interstate coupling) at (x,phi)."
@inline function molecular_terms(m, q)
    # Fused hot-loop form of diabatic_potential. Keep its arithmetic order to
    # preserve trajectory paths at grazing crossings. Tests compare both forms.
    x=q[1]
    a=1-cos(q[2])
    v0=m.E0+m.W0/2*a+m.omega_x/2*x*x
    v1=m.E1-m.W1/2*a+m.omega_x/2*x*x+m.kappa*x
    ((v0-v1)/2, m.lambda*x)
end

"""Analytic ground vacuum and normalised FC packet for the fixed operator input.

x_points/phi_points are flattened grid coordinates. Angles are measured from cis.
The vacuum retains its continuum normalisation. FC is normalised on the grid.
These packets are independent of the coupled DVR ground eigenvector.
"""
function operator_reference_packets(model, x_points, phi_points, area)
    # Independent analytic re-derivation for Figure 3, not a trajectory launch.
    # Keep it independent so the operator check can detect preparation mistakes.
    massx, massphi = 1/model["inverse_mass_x"], 1/model["inverse_mass_phi"]
    wx = sqrt((model["omega_x"]-2model["lambda"]^2/(model["E1"]-model["E0"]))/massx)
    wp = sqrt(model["W0"]/(2massphi))
    sx, sp = sqrt(1/(2massx*wx)), sqrt(1/(2massphi*wp))
    vacuum = exp.(-x_points .^ 2/(4sx^2) .- phi_points .^ 2/(4sp^2))*sqrt(area/(2pi*sx*sp))
    fc_packet = exp.(-x_points .^ 2/2 .- phi_points .^ 2/(4sp^2))
    fc_packet ./= norm(fc_packet)
    (; vacuum, fc_packet, sx, sp)
end

# Vibronic basis construction: build the 2S2M DVR Hamiltonian, solve its exact
# reflection-parity blocks for Figure 1, or only the positive block for dynamics.

"""
A verified set of retained vibronic eigenstates: DVR grids, ascending
energies, full-space eigenvectors (columns, S0 block stacked above S1), the
parity sector, and the quality metrics recorded at build time.
next_relative_energy_ev is the first relative energy above the retained set
(when known), recording the cutoff margin.
"""
struct VibronicBasis
    nx::Int
    nphi::Int
    x::Vector{Float64}
    phi::Vector{Float64}
    dx::Float64
    dphi::Float64
    energies::Vector{Float64}
    vectors::Matrix{Float64}
    parity::Symbol
    ground_energy::Float64
    maximum_residual::Float64
    maximum_orthogonality_error::Float64
    next_relative_energy_ev::Union{Nothing,Float64}
end

# The fixed-count production manifold includes one state 1.410 meV above
# the nominal 3 eV boundary. This reported margin is metadata, not a second
# state-selection rule. derive_dynamic_basis retains expected_states entries.
const BASIS_CUTOFF_BOUNDARY_TOLERANCE_EV = 2.0e-3
const PARITY_PURITY_TOLERANCE = 1.0e-8

# Full-space permutation implementing phi -> -phi on every x node and both
# electronic sheets. Flat DVR vectors store phi fastest.
function vibronic_reflection_permutation(nx::Int, phi::AbstractVector, phi_lo::Real, phi_hi::Real)
    torsional = reflection_permutation(phi, phi_lo, phi_hi)
    nphi = length(phi)
    nuclear = Vector{Int}(undef, nx * nphi)
    for ix = 0:(nx-1), iphi = 1:nphi
        nuclear[ix*nphi+iphi] = ix * nphi + torsional[iphi]
    end
    nd = length(nuclear)
    return vcat(nuclear, nd .+ nuclear)
end

"Parity expectation value of every all-parity eigenvector."
function parity_expectations(config::StudyConfig, basis::VibronicBasis)

    permutation =
        vibronic_reflection_permutation(basis.nx, basis.phi, config.grid.phi_lo, config.grid.phi_hi)
    expectations = Vector{Float64}(undef, length(basis.energies))
    for state in eachindex(expectations)
        vector = view(basis.vectors, :, state)
        expectations[state] = dot(vector, view(basis.vectors, permutation, state))
    end
    return expectations
end

# Build the full all-parity sinc/Fourier DVR Hamiltonian sampled on the
# configured coordinate grid.
function _build_full_dvr_hamiltonian(config::StudyConfig)
    model = build_hamiltonian_2S2M(
        Nx = config.grid.nx,
        Nphi = config.grid.nphi,
        x_range = (config.grid.x_lo, config.grid.x_hi),
        params = model_params(config),
    )
    return model, model.H
end

# Map retained eigenvectors back to the full space, canonicalise signs,
# verify residuals and orthogonality against hard thresholds, package as a
# VibronicBasis.
function _basis_from_eigenpairs(model, eigenpairs, retained::Int, parity::Symbol)
    reduced_vectors = eigenpairs.vectors[:, 1:retained]
    vectors = Matrix(reduced_vectors)
    canonicalize_eigenvectors!(vectors)
    values = eigenpairs.values[1:retained]
    residuals = eigenpair_residuals(model.H, vectors, values)
    gram = vectors' * vectors
    for index in axes(gram, 1)
        gram[index, index] -= 1.0
    end
    orthogonality = maximum(abs, gram)
    # An inaccurate eigenpair would change every subsequent transition frequency
    # and matrix element. Stop before it becomes a propagation basis.
    maximum(residuals) < 5e-9 ||
        error("maximum eigenpair residual $(maximum(residuals)) is too large")
    # A nonorthogonal basis invalidates traces and the projected BR generator.
    orthogonality < 5e-9 || error("maximum orthogonality error $orthogonality is too large")
    next_energy =
        length(eigenpairs.values) > retained ?
        eigenpairs.values[retained+1] - eigenpairs.values[1] : nothing
    return VibronicBasis(
        model.Nx,
        model.Nphi,
        model.x,
        model.phi,
        model.dx,
        model.dphi,
        values,
        vectors,
        parity,
        values[1],
        maximum(residuals),
        orthogonality,
        next_energy,
    )
end

"""
Select the positive-parity dynamics basis from the merged all-parity
structural eigensystem. The paper retains its lowest 856 positive-parity states.
The last lies 1.410 meV above the nominal 3 eV boundary.
"""
function derive_dynamic_basis(config::StudyConfig, structural::VibronicBasis)

    parity = parity_expectations(config, structural)

    positive = findall(>(1.0 - PARITY_PURITY_TOLERANCE), parity)

    relative = structural.energies[positive] .- structural.energies[positive[1]]

    retained = config.basis.expected_states

    selected = positive[1:retained]
    vectors = Matrix(structural.vectors[:, selected])
    values = structural.energies[selected]
    next_energy = length(positive) > retained ? relative[retained+1] : nothing
    return VibronicBasis(
        structural.nx,
        structural.nphi,
        structural.x,
        structural.phi,
        structural.dx,
        structural.dphi,
        values,
        vectors,
        :positive,
        values[1],
        structural.maximum_residual,
        structural.maximum_orthogonality_error,
        next_energy,
    )
end

"""
Build the structural basis from the exact reflection sectors of one full DVR
Hamiltonian, globally merging both sector spectra.
"""
function compute_structural_basis(config::StudyConfig)
    model, H = _build_full_dvr_hamiltonian(config)
    count = min(config.basis.structural_states, size(H, 1))
    permutation =
        vibronic_reflection_permutation(model.Nx, model.phi, config.grid.phi_lo, config.grid.phi_hi)
    eigenpairs = parity_block_eigenpairs(H, permutation, count)
    return _basis_from_eigenpairs(model, eigenpairs, count, :all)
end

"""Solve the positive-parity dynamics sector without computing Figure 1's spectrum."""
function compute_dynamic_basis(config::StudyConfig)
    model, H = _build_full_dvr_hamiltonian(config)
    permutation =
        vibronic_reflection_permutation(model.Nx, model.phi, config.grid.phi_lo, config.grid.phi_hi)
    positive = parity_sector_transforms(permutation).plus
    block = sparse(transpose(positive) * H * positive)
    dropzeros!(block)
    retained = config.basis.expected_states
    # An extra eigenvalue records the cutoff margin. Only retained states propagate.
    pairs = dense_partial_eigenpairs(block, min(retained + 1, size(block, 1)))
    eigenpairs = (values = pairs.values, vectors = positive * pairs.vectors[:, 1:retained])
    return _basis_from_eigenpairs(model, eigenpairs, retained, :positive)
end

# Per-state S0/S1 electronic weights of a basis.
function electronic_weights(basis::VibronicBasis)
    nd = basis.nx * basis.nphi
    s0 = vec(sum(abs2, @view(basis.vectors[1:nd, :]); dims = 1))
    s1 = vec(sum(abs2, @view(basis.vectors[(nd+1):2nd, :]); dims = 1))
    return (; s0, s1)
end

# Figure 1's U/C/L indices plus potential-energy cuts on x=0. C uses the mean
# crossing energy sampled at the nearest phi nodes. U uses the upper-surface
# maximum minus the ground-state offset defined below. Stored indices are
# one-based. The figure displays U above C above L.
function representative_ucl_states(config::StudyConfig, basis::VibronicBasis)
    p = config.model
    phi = basis.phi
    cuts = diabatic_potential.(Ref(p), 0.0, phi)
    v0 = first.(cuts)
    v1 = last.(cuts)
    lower = min.(v0, v1)
    upper = max.(v0, v1)
    relative = basis.energies .- basis.energies[1]

    lower_state = 1
    lower_offset = basis.energies[lower_state] - minimum(lower)
    upper_target_absolute = maximum(upper) - lower_offset
    upper_target = upper_target_absolute - basis.energies[1]
    difference = v0 .- v1
    crossing_energies = Float64[]
    for index = 1:(length(phi)-1)
        difference[index] * difference[index+1] < 0 || continue
        fraction = difference[index] / (difference[index] - difference[index+1])
        crossing_phi = phi[index] + fraction * (phi[index+1] - phi[index])
        nearest_node = argmin(abs.(phi .- crossing_phi))
        push!(crossing_energies, 0.5 * (v0[nearest_node] + v1[nearest_node]))
    end

    crossing_target = mean(crossing_energies) - basis.energies[1]
    crossing_state = argmin(abs.(relative .- crossing_target))
    upper_state = argmin(abs.(relative .- upper_target))
    return (
        upper = upper_state,
        crossing = crossing_state,
        lower = lower_state,
        lower_pes = lower .- basis.energies[1],
        upper_pes = upper .- basis.energies[1],
        lower_offset_ev = lower_offset,
        upper_offset_ev = maximum(upper) - basis.energies[upper_state],
        crossing_target_ev = crossing_target,
    )
end

# Squared DVR coefficients of one eigenstate, reshaped to (x,phi) per sheet.
# These sum to electronic weights. Divide by dx*dphi to obtain a density.
function state_density(basis::VibronicBasis, state::Int)

    nd = basis.nx * basis.nphi
    reshape_grid(values) = permutedims(reshape(values, basis.nphi, basis.nx), (2, 1))
    return (
        s0 = reshape_grid(abs2.(@view basis.vectors[1:nd, state])),
        s1 = reshape_grid(abs2.(@view basis.vectors[(nd+1):2nd, state])),
    )
end

# NPZ payload for a basis cache: grids, energies, eigenvectors, electronic
# weights, quality metrics, and the model parameters (a cache is
# self-describing). A "structure" purpose additionally records the Figure 1
# representative states and PES cuts.
function basis_payload(config::StudyConfig, basis::VibronicBasis; purpose::String)
    weights = electronic_weights(basis)
    payload = Dict{String,Any}(
        "schema_version" => Int64[2],
        "purpose" => Vector{UInt8}(codeunits(purpose)),
        "Nx" => Int64[basis.nx],
        "Nphi" => Int64[basis.nphi],
        "Nd" => Int64[basis.nx*basis.nphi],
        "x" => basis.x,
        "phi" => basis.phi,
        "dx" => Float64[basis.dx],
        "dphi" => Float64[basis.dphi],
        "eps" => basis.energies,
        "relative_energies_ev" => basis.energies .- basis.energies[1],
        "vecs" => basis.vectors,
        "s0_wt" => weights.s0,
        "s1_wt" => weights.s1,
        "parity_code" => Int64[basis.parity == :positive ? 1 : 0],
        "ground_energy_ev" => Float64[basis.ground_energy],
        "maximum_eigen_residual" => Float64[basis.maximum_residual],
        "orthogonality_max_error" => Float64[basis.maximum_orthogonality_error],
        "next_relative_energy_ev" => Float64[basis.next_relative_energy_ev === nothing ? NaN :
                basis.next_relative_energy_ev],
        "E0" => Float64[config.model.E0],
        "E1" => Float64[config.model.E1],
        "W0" => Float64[config.model.W0],
        "W1" => Float64[config.model.W1],
        "OMEGA_X" => Float64[config.model.omega_x],
        "KAPPA" => Float64[config.model.kappa],
        "LAMBDA" => Float64[config.model.lambda],
        "M_INV_X" => Float64[config.model.inverse_mass_x],
        "M_INV_PHI" => Float64[config.model.inverse_mass_phi],
    )
    if purpose == "dynamics"

        relative = basis.energies .- basis.energies[1]
        payload["selection_method"] = Vector{UInt8}(codeunits("lowest positive-parity eigenstates"))
        payload["nominal_energy_cutoff_ev"] = Float64[config.basis.energy_cutoff_ev]
        payload["cutoff_boundary_tolerance_ev"] = Float64[BASIS_CUTOFF_BOUNDARY_TOLERANCE_EV]
        payload["states_at_or_below_nominal_cutoff"] =
            Int64[count(<=(config.basis.energy_cutoff_ev), relative),]
    end
    if purpose == "structure"
        ucl = representative_ucl_states(config, basis)
        payload["representative_states_1based"] = Int64[ucl.upper, ucl.crossing, ucl.lower]
        payload["lower_pes_ev"] = ucl.lower_pes
        payload["upper_pes_ev"] = ucl.upper_pes
        payload["lower_state_offset_above_pes_min_ev"] = Float64[ucl.lower_offset_ev]
        payload["upper_state_offset_below_pes_max_ev"] = Float64[ucl.upper_offset_ev]
        payload["crossing_state_target_ev"] = Float64[ucl.crossing_target_ev]
    end
    return payload
end
# Observables computed from retained-basis states or gridded densities:
# fixed-diabatic coordinate densities, cis/trans projections, and conditioned yields.
# Density arrays follow the package convention
# `(sheet, x, phi[, frame])` with sheet 1 = S0, sheet 2 = S1.

# S0 and S1 sheet wavefunction blocks of a basis (views, no copy).
function sheet_wavefunctions(basis::VibronicBasis)
    nd = basis.nx * basis.nphi
    return @view(basis.vectors[1:nd, :]), @view(basis.vectors[(nd+1):2nd, :])
end

# Reshape a flat phi-fastest grid vector into the basis's (x, phi) matrix.
reshape_grid(values::AbstractVector, basis::VibronicBasis) =
    permutedims(reshape(values, basis.nphi, basis.nx), (2, 1))

"""
Fixed-diabatic coordinate densities of a retained-basis density matrix:
density[s, ix, ip] = sum_nm psi_s[g, n] Re(rho[n, m]) psi_s[g, m], divided
by the cell area so the result integrates (not sums) to the populations.
Returns (2, nx, nphi).
"""
function reconstruct_sheet_density(basis::VibronicBasis, rho::AbstractMatrix)
    psi0, psi1 = sheet_wavefunctions(basis)
    # The DVR eigenvectors are real, so only Re(rho) contributes to this
    # coordinate diagonal. Imaginary coherences remain in the stored operator.
    real_rho = real.(rho)
    function one_sheet(psi)
        transformed = psi * real_rho
        density = vec(sum(transformed .* psi; dims = 2))
        density ./= basis.dx * basis.dphi
        return reshape_grid(density, basis)
    end
    return cat(one_sheet(psi0), one_sheet(psi1); dims = 3) |> x -> permutedims(x, (3, 1, 2))
end

"Coordinate diagonal of a population-only state, without a dense operator product."
function reconstruct_sheet_density(basis::VibronicBasis, rho::Diagonal)
    psi0, psi1 = sheet_wavefunctions(basis)
    populations = real.(rho.diag)
    function one_sheet(psi)
        density = abs2.(psi) * populations
        density ./= basis.dx * basis.dphi
        return reshape_grid(density, basis)
    end
    return cat(one_sheet(psi0), one_sheet(psi1); dims = 3) |> x -> permutedims(x, (3, 1, 2))
end

"Integrated population of each sheet of a (2, nx, nphi) density."
function sheet_populations(density::AbstractArray{<:Real,3}, dx::Real, dphi::Real)

    return [sum(@view density[s, :, :]) * dx * dphi for s = 1:2]
end

# Wrap an angle into [-pi, pi), the signed displacement from the cis minimum.
function wrapped_phi(phi::Real)
    return mod(Float64(phi) + pi, 2pi) - pi
end

# Fraction of one angle assigned to the cis region: 1 inside |phi| < pi/2,
# 0 outside, 1/2 exactly on the boundary so boundary points split evenly.
function cis_weight(phi::Real)
    distance = abs(wrapped_phi(phi))
    isapprox(distance, pi / 2; atol = 1e-12, rtol = 0.0) && return 0.5
    return distance < pi / 2 ? 1.0 : 0.0
end

# Per-grid-point cis and trans weights (cis + trans == 1 everywhere).
function cis_trans_weights(phi::AbstractVector)
    cis = [cis_weight(value) for value in phi]
    return cis, 1.0 .- cis
end

"Populations of a (2, nx, nphi) density resolved by sheet (rows: S0, S1) and torsional region (columns: cis, trans)."
function cis_trans_sheet_populations(
    density::AbstractArray{<:Real,3},
    x::AbstractVector,
    phi::AbstractVector,
)

    dx = x[2] - x[1]
    dphi = phi[2] - phi[1]
    cis, trans = cis_trans_weights(phi)
    output = zeros(Float64, 2, 2)
    for sheet = 1:2
        output[sheet, 1] = sum(@view(density[sheet, :, :]) .* reshape(cis, 1, :)) * dx * dphi
        output[sheet, 2] = sum(@view(density[sheet, :, :]) .* reshape(trans, 1, :)) * dx * dphi
    end
    return output
end

"Conditioned yield trans-S1/(cis-S0+trans-S1), or NaN if the denominator is nonpositive."
function quantum_yield(density::AbstractArray{<:Real,3}, x, phi)
    projected = cis_trans_sheet_populations(density, x, phi)
    denominator = projected[1, 1] + projected[2, 2]
    # No positive cis-S0/trans-S1 population means no defined conditional yield.
    return denominator > 0 ? projected[2, 2] / denominator : NaN
end

"quantum_yield for every frame of a (2, nx, nphi, nframes) array."
function quantum_yield_curve(densities::AbstractArray{<:Real,4}, x, phi)
    return [quantum_yield(@view(densities[:, :, :, frame]), x, phi) for frame in axes(densities, 4)]
end
# Bundle the grids, retained sheet wavefunctions, and model parameters the
# launch and radiative constructors need.
function quantum_runtime(config::StudyConfig, basis::VibronicBasis)
    psi0, psi1 = sheet_wavefunctions(basis)
    return (
        eps = basis.energies,
        psi0 = Matrix(psi0),
        psi1 = Matrix(psi1),
        x = basis.x,
        phi = basis.phi,
        params = model_params(config),
    )
end

# Numerical Figure 1 payload. Rendering lives in plotters/plot_figure1.jl.

const EV_TO_WAVENUMBER_MANUSCRIPT = 8065.544005

# Figure 1 renderer input from the all-parity structural basis: per-state
# torsional marginals and S1 fractions, the three representative state
# densities, the diabatic/adiabatic PES cuts in manuscript wavenumber units,
# and the model parameters.
function figure1_plot_payload(config::StudyConfig, basis::VibronicBasis)

    representatives = representative_ucl_states(config, basis)
    row_states = Int[representatives.upper, representatives.crossing, representatives.lower]
    psi0, psi1 = sheet_wavefunctions(basis)
    nstates = length(basis.energies)
    marginal_s0 = zeros(Float64, basis.nphi, nstates)
    marginal_s1 = zeros(Float64, basis.nphi, nstates)
    nd = basis.nx * basis.nphi
    for iphi = 1:basis.nphi
        # Fixed-phi stripe of the phi-fastest flat grid ordering.
        indices = iphi:basis.nphi:nd
        marginal_s0[iphi, :] .= vec(sum(abs2, @view(psi0[indices, :]); dims = 1))
        marginal_s1[iphi, :] .= vec(sum(abs2, @view(psi1[indices, :]); dims = 1))
    end
    # A vanishing marginal carries no electronic fraction. Avoid 0/0 in the
    # colour data for grid points with negligible wavefunction support.
    marginal_fraction = marginal_s1 ./ max.(marginal_s0 .+ marginal_s1, eps(Float64))

    P0_rows = zeros(Float64, 3, basis.nx, basis.nphi)
    P1_rows = similar(P0_rows)
    for (row, state) in enumerate(row_states)
        density = state_density(basis, state)
        P0_rows[row, :, :] .= density.s0
        P1_rows[row, :, :] .= density.s1
    end

    params = model_params(config)
    v00 = zeros(Float64, basis.nphi)
    v11 = similar(v00)
    vminus = similar(v00)
    vplus = similar(v00)
    q = zeros(Float64, 2)
    for iphi in eachindex(basis.phi)
        q[2] = basis.phi[iphi]
        left, coupling, right = diabatic_terms(params, q)
        center = 0.5 * (left + right)
        radius = hypot(0.5 * (left - right), coupling)
        v00[iphi] = left
        v11[iphi] = right
        vminus[iphi] = center - radius
        vplus[iphi] = center + radius
    end
    shift(values) = (values .- basis.energies[1]) .* EV_TO_WAVENUMBER_MANUSCRIPT
    V00_cm = shift(v00)
    V11_cm = shift(v11)
    Vm_cm = shift(vminus)
    Vp_cm = shift(vplus)
    energies_cm = (basis.energies .- basis.energies[1]) .* EV_TO_WAVENUMBER_MANUSCRIPT

    return Dict{String,Any}(
        "x" => basis.x,
        "phi_sorted" => rad2deg.(basis.phi),
        "visible_levels" => Int64.(collect(1:nstates)),
        "eps_cm_visible" => energies_cm,
        "marginal_frac" => marginal_fraction,
        "V00_cm" => V00_cm,
        "V11_cm" => V11_cm,
        "Vm_cm" => Vm_cm,
        "Vp_cm" => Vp_cm,
        "P0_rows" => P0_rows,
        "P1_rows" => P1_rows,
        "row_states" => Int64.(row_states),
        "rep_states_input" => Int64.(reverse(row_states)),
        "x_slice" => Float64[0.0],
        "n_phi_segments" => Int64[basis.nphi],
        "n_color_bins" => Int64[90],
        "y_min" => Float64[minimum(Vm_cm)-500.0],
        "y_max" => Float64[maximum(Vp_cm)+500.0],
        "E0" => Float64[config.model.E0],
        "E1" => Float64[config.model.E1],
        "W0" => Float64[config.model.W0],
        "W1" => Float64[config.model.W1],
        "OMEGA_X" => Float64[config.model.omega_x],
        "KAPPA" => Float64[config.model.kappa],
        "LAMBDA" => Float64[config.model.lambda],
        "M_INV_X" => Float64[config.model.inverse_mass_x],
        "M_INV_PHI" => Float64[config.model.inverse_mass_phi],
    )
end


export TwoStateTwoModeParams,
    model_params,
    diabatic_terms,
    build_hamiltonian_2S2M,
    idx,
    molecular_terms,
    VibronicBasis,
    compute_structural_basis,
    compute_dynamic_basis,
    derive_dynamic_basis,
    basis_payload,
    sheet_wavefunctions,
    reconstruct_sheet_density,
    sheet_populations,
    quantum_yield_curve,
    quantum_runtime,
    figure1_plot_payload,
    operator_reference_packets
end
