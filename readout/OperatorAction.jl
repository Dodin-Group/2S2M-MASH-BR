# Figure 5 uses 44 primitive kets projected onto all 856 vibronic states. Build them once with
# scripts/build_figure5_reference.jl. The columns compare a one-step FC increment, three independent
# optical source increments and the normalised FC minus PSBR optical preparation before FC
# propagation.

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
    # Condition on an excited block only if it carries positive weight.
    population > 0 || error("Figure 5 preparation has no positive excited weight")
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
    # Use the coupled vibronic ground eigenstate for the common displayed reference. The independent
    # MASH source uses the lower-surface harmonic vacuum.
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
    # Compare the initial FC preparation with the PSBR optical preparation before applying any FC
    # phonon increment.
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
    # Form the signed differences before transforming to coordinates and taking moduli. Scale FC by
    # its post-action maximum, radiation by dt*max(r_i), and each displayed sheet by its own maximum.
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
    # Leave an empty electronic sheet at zero when normalising the display.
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
    npzwrite(joinpath(dirname(destination), "figure5_raw_operators.npz"), data)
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
            "difference"=>"FC minus radiative PSBR preparation: normalised initial FC excited block minus normalised PSBR radiative excited block; no MASH input",
            "operator_traces"=>[real(tr(raw[i, :, :])) for i = 1:5],
            "coordinate_trace_errors"=>[
                abs(sum(coordinates[i, :, :, :])*area-real(tr(raw[i, :, :]))) for i = 1:5
            ],
            "wall_seconds"=>time()-started,
        ),
    )
    destination
end
