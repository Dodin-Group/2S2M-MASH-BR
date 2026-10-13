# Dynamics-independent operator-action validation for Figure 3.
# The fixed input holds 44 primitive kets projected into all 856 retained states,
# their coordinate transforms, optical rates and correlation-derived FC actions.
# It contains no MASH matrix and is not a 44-state dynamical truncation.
# scripts/build_figure3_reference.jl prepares these projections once from an
# eigenbasis. Rendering needs no runtime DVR solve, trajectories or factor cache.
#
# Columns are the FC state plus its Hamiltonian/phonon increment, the common
# optical-ground projector plus each of the three independent source increments,
# and the PSBR-only normalised preparation difference. dt_fs scales the actions.
# These are linearised states, not integrated trajectories or positivity repairs.
# The final column uses the initial FC state, before its phonon/Hamiltonian action.

"""Matrix and coordinate diagonal of exactly the same retained operator K*C*K'."""
function figure3_project(kets, coordinate_kets, C)
    rho = kets*C*kets'
    coordinate = real.(vec(sum((coordinate_kets*C) .* conj.(coordinate_kets); dims = 2)))
    (rho+rho')/2, coordinate
end

"""Remove the fixed optical-ground row/column before normalising and subtracting."""
function figure3_excited(kets, coordinate_kets, ground, ground_coordinate, C)
    overlap = vec(ground'*kets)
    K = kets-ground*transpose(overlap)
    G = coordinate_kets-ground_coordinate*transpose(overlap)
    rho, coordinate = figure3_project(K, G, C)
    population = real(tr(rho))
    # Conditioning an absent or nonpositive excited weight would invent a shape.
    population > 0 || error("Figure 3 preparation has no positive excited weight")
    rho/population, coordinate/population
end

function compute_figure3_operators(source; dt_fs = 1.0)
    data = npzread(source)
    configuration = TOML.parse(String(copy(data["model_toml"])))
    names = split(String(copy(data["ket_names"])), '\n')
    index = Dict(name=>i for (i, name) in enumerate(names))
    K, G = data["kets"], data["coordinate_kets"]
    n, nk = size(K)
    f, g, q = index["fc"], index["ground"], index["optical_gain"]
    # g=e1 in the coupled vibronic eigenbasis, not a pure diabatic S0 ket.
    # This common displayed reference differs from the analytic harmonic
    # nuclear vacuum used in the independent MASH source.
    C0 = zeros(ComplexF64, nk, nk)
    C0[f, f]=1
    D = zeros(ComplexF64, nk, nk)
    D[index["h_fc"], f] = -1im
    D[f, index["h_fc"]] = 1im
    D[index["mplus_fc"], f] = -1
    D[f, index["mminus_adjoint_fc"]] = -1
    for bath in ("x", "phi")
        D[index["pplus_$(bath)_fc"], index["a_$(bath)_fc"]] += 1
        D[index["a_$(bath)_fc"], index["pminus_adjoint_$(bath)_fc"]] += 1
    end
    Cfc = C0+dt_fs*D
    source_coefficients = figure3_mannouch_source(data, configuration)
    Cmash = dt_fs*source_coefficients
    Cmash[g, g] += 1
    rates = vec(data["pump_rates_fs"])
    Cpsbr = zeros(ComplexF64, nk, nk)
    Cpsbr[g, g] = 1-dt_fs*sum(rates)
    Cpsbr[q, q]=dt_fs
    fc, fc_grid = figure3_project(K, G, Cfc)
    mash, mash_grid = figure3_project(K, G, Cmash)
    psbr, psbr_grid = figure3_project(K, G, Cpsbr)
    ground, ground_grid = K[:, g], G[:, g]
    sbr = complex.(Matrix(Diagonal(dt_fs*rates))) + (1-dt_fs*sum(rates))*(ground*ground')
    sbr_grid = dt_fs*vec(data["sbr_gain_coordinate"]) + (1-dt_fs*sum(rates))*abs2.(ground_grid)
    # The PSBR-only preparation comparison excludes the subsequent FC action.
    fc_prepared, fc_prepared_grid = figure3_excited(K, G, ground, ground_grid, C0)
    rad_prepared, rad_prepared_grid = figure3_excited(K, G, ground, ground_grid, Cpsbr)
    matrices = cat(
        (reshape(a, 1, n, n) for a in (fc, mash, psbr, sbr, fc_prepared-rad_prepared))...;
        dims = 1,
    )
    nx, np = length(data["x"]), length(data["phi_deg"])
    coordinates = zeros(5, 2, nx, np)
    for (i, grid) in
        enumerate((fc_grid, mash_grid, psbr_grid, sbr_grid, fc_prepared_grid-rad_prepared_grid))
        coordinates[i, :, :, :] .= permutedims(reshape(grid, np, nx, 2), (3, 2, 1))
    end
    initial_fc, _ = figure3_project(K, G, C0)
    Dict{String,Any}(
        "matrices"=>matrices,
        "coordinate_panels_signed"=>coordinates,
        "x"=>data["x"],
        "phi_deg"=>data["phi_deg"],
        "nstates"=>[n],
        "matrix_pool"=>[8],
        "target_time_fs"=>[dt_fs],
        "fc_response_scale"=>[maximum(abs, fc)],
        "radiative_response_scale"=>[dt_fs*maximum(rates)],
        "fc_initial"=>initial_fc,
        "ground_projector"=>ground*ground',
        "fc_increment"=>fc-initial_fc,
        "mash_increment"=>K*(dt_fs*source_coefficients)*K',
        "fc_prepared"=>fc_prepared,
        "radiative_prepared"=>rad_prepared,
    )
end

function pool_magnitude(a, block)
    n = size(a, 1)
    p=cld(n, block)
    [
        maximum(abs, @view a[((i-1)*block+1):min(i*block, n), ((j-1)*block+1):min(j*block, n)]) for
        i = 1:p, j = 1:p
    ]
end

function prepare_figure3_plot(source, destination)
    # Rebuild via: julia --project=. --threads=8 scripts/readout.jl figure3
    # Render via: python3 plotters/plot_figure3.py
    # Raw complex operators and signed coordinate diagonals are saved separately
    # from display arrays. Modulus is applied AFTER coordinate transformation.
    # All upper panels use one LogNorm after amplitude scaling: FC by its maximum
    # after the action, radiation by dt*max(r_i), preparation difference by 1. The ground
    # entry saturates. Each lower sheet uses its own maximum: shape, not relative
    # population. No Gaussian filter or power-law contrast is applied.
    started = time()
    data = compute_figure3_operators(source)
    raw, coordinates = data["matrices"], data["coordinate_panels_signed"]
    n, block = only(data["nstates"]), only(data["matrix_pool"])
    fc, rad = only(data["fc_response_scale"]), only(data["radiative_response_scale"])
    matrices = zeros(5, cld(n, block), cld(n, block))
    for i = 1:5
        matrices[i, :, :] = pool_magnitude(raw[i, :, :], block)/(i==1 ? fc : i==5 ? 1.0 : rad)
    end
    scales = maximum(abs.(coordinates); dims = (3, 4))
    # An identically zero sheet should remain zero, not become NaN on display.
    display = abs.(coordinates) ./ ifelse.(scales .== 0, 1.0, scales)
    mkpath(dirname(destination))
    npzwrite(
        destination,
        Dict(
            "matrices"=>matrices,
            "coordinate_display"=>display,
            "x"=>data["x"],
            "phi_deg"=>data["phi_deg"],
            "nstates"=>[n],
            "matrix_pool"=>[block],
            "coordinate_scales"=>dropdims(scales; dims = (3, 4)),
        ),
    )
    npzwrite(joinpath(dirname(destination), "figure3_raw_operators.npz"), data)
    area = (data["x"][2]-data["x"][1])*deg2rad(data["phi_deg"][2]-data["phi_deg"][1])
    write_json(
        destination*".json",
        Dict(
            "DVR_independent"=>true,
            "states"=>n,
            "target_time_fs"=>1.0,
            "method"=>"Mannouch two-state MASH",
            "construction"=>"independent instantaneous source; exact spin moments and Gaussian inverse Wigner",
            "trajectory_inputs"=>false,
            "stored_MASH_operator_input"=>false,
            "ground_reference"=>"fixed optical-ground dyad; harmonic vacuum defines only the independent MASH source",
            "difference"=>"PSBR-only preparation comparison: normalised initial FC excited block minus normalised PSBR radiative excited block; no MASH input",
            "operator_traces"=>[real(tr(raw[i, :, :])) for i = 1:5],
            "coordinate_trace_errors"=>[
                abs(sum(coordinates[i, :, :, :])*area-real(tr(raw[i, :, :]))) for i = 1:5
            ],
            "wall_seconds"=>time()-started,
        ),
    )
    destination
end
