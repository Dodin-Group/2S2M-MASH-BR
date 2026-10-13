#= Build the compact fixed projection input, not a MASH result.

This maintenance script uses an existing eigenbasis once. The FC phonon action
is constructed directly from the bath correlation, without a BR factor cache.
Normal Figure 3 production uses neither a runtime DVR nor trajectory outputs.
The input contains 44 projected primitive kets, not five density matrices.
=#
include("run_quantum.jl")
using MashBR: Readout
using .Readout, MashBR.Settings, TOML

function build_figure3_reference()
    BLAS.set_num_threads(Threads.nthreads())
    started = time()
    config = paper_config()
    settings = load_settings()
    basis = load_vibronic_basis(joinpath(RUN, "output/paper/basis/dynamics.npz"))
    V, x, phi = basis.vectors, basis.x, basis.phi
    n, nd = size(V, 2), length(x)*length(phi)
    area = basis.dx*basis.dphi
    x_points = repeat(x; inner = length(phi))
    phi_points = repeat(TwoStateTwoMode.wrapped_phi.(phi), length(x))
    model = settings["model"]
    (; vacuum, fc_packet, sx, sp) = operator_reference_packets(model, x_points, phi_points, area)
    fc = complex.(V[(nd+1):end, :]'*fc_packet)
    fc ./= norm(fc)
    ground = zeros(ComplexF64, n)
    ground[config.radiation.ground_index]=1
    bath = radiative_br_bath(config, basis)
    optical = zeros(ComplexF64, n)
    optical[bath.bright_indices] = vec(bath.pump_factors)/sqrt(HBAR_EV_FS)
    psi1 = @view V[(nd+1):end, :]
    Aops = operator_reference_phonons(psi1, x_points, phi_points)
    phonons = continuum_phonon_config(config)
    actions = [
        phonon_action_ket(A, basis.energies, b, fc)/HBAR_EV_FS for
        (A, b) in zip(Aops, (phonons.xbath, phonons.phibath))
    ]
    loss = sum(A*p for (A, p) in zip(Aops, actions))
    names = ["ground", "fc", "h_fc", "mplus_fc", "mminus_adjoint_fc", "optical_gain"]
    columns = [
        ground,
        fc,
        (basis.energies .- basis.energies[1]) .* fc/HBAR_EV_FS,
        loss,
        copy(loss),
        optical,
    ]
    for (i, name) in enumerate(("x", "phi"))
        append!(names, ["a_$(name)_fc", "pplus_$(name)_fc", "pminus_adjoint_$(name)_fc"])
        append!(columns, [Aops[i]*fc, actions[i], copy(actions[i])])
    end
    powers, harmonics = Int[], Int[]
    for p = 0:3, m = -3:3
        p+abs(m)<=3 || continue
        push!(powers, p)
        push!(harmonics, m)
    end
    for sheet = 0:1, (p, m) in zip(powers, harmonics)
        primitive = vacuum .* x_points .^ p .* cis.(m .* phi_points ./ 2)
        ket = V[(sheet*nd+1):((sheet+1)*nd), :]'*primitive
        push!(names, "mash_$(sheet)_$(p)_$(m)")
        push!(columns, ket)
    end
    K = hcat(columns...)
    G = V*K/sqrt(area)
    rates = abs2.(optical)
    sbr_gain = abs2.(V)*rates/area
    stream = IOBuffer()
    TOML.print(stream, settings)
    payload = Dict(
        "kets"=>K,
        "coordinate_kets"=>G,
        "ket_names"=>collect(codeunits(join(names, '\n'))),
        "model_toml"=>take!(stream),
        "mash_powers"=>powers,
        "mash_harmonics"=>harmonics,
        "x"=>x,
        "phi_deg"=>rad2deg.(phi),
        "pump_rates_fs"=>rates,
        "sbr_gain_coordinate"=>sbr_gain,
        "sigma_x"=>[sx],
        "sigma_phi"=>[sp],
    )
    path = joinpath(BASE, "readout/data/figure3_reference.npz")
    temporary = path * ".tmp.npz"
    npzwrite(temporary, payload)
    result = compute_figure3_operators(temporary)

    # The production factors enter only this comparison, never the reference
    # construction above. A mismatch must not silently alter the independent input.
    Bplus = Bath.build_Bplus_matrices(basis.energies, phonons)
    Pp, Pm, Lp, Lm, omega =
        PollardFriesner.build_factorized_br_ingredients(Aops, Bplus, basis.energies)
    ops = PollardFriesner.factorized_br_operators(
        Aops = Aops,
        Pplus = Pp,
        Pminus = Pm,
        Lambda_plus_ops = Lp,
        Lambda_minus_ops = Lm,
        omega = omega,
    )
    rho = fc*fc'
    derivative = similar(rho)
    PollardFriesner.apply_factorized_br_rhs!(derivative, rho, ops, PollardFriesner.BRWorkspace(n))
    fc_error = maximum(abs, result["matrices"][1, :, :]-(rho+derivative/HBAR_EV_FS))
    rad_rhs = zeros(ComplexF64, n, n)
    Bath.apply_radiative_rhs!(
        rad_rhs,
        ground*ground',
        bath,
        Bath.RadiativeWorkspace(n, bath.n_bright),
    )
    rad_error = maximum(abs, result["matrices"][3, :, :]-(ground*ground'+rad_rhs/HBAR_EV_FS))
    coordinate_errors = Float64[]
    for i = 1:5
        direct = real.(vec(sum((V*result["matrices"][i, :, :]) .* V; dims = 2)))/area
        grid = vec(permutedims(result["coordinate_panels_signed"][i, :, :, :], (3, 2, 1)))
        push!(coordinate_errors, maximum(abs, direct-grid))
    end
    # Without these agreements the compressed reference would not represent the
    # declared BR generator or the same top/bottom operator.
    fc_error<1e-12 && rad_error<1e-18 && maximum(coordinate_errors)<1e-12 ||
        error("Figure 3 fixed projection disagrees with its defining operators")
    mv(temporary, path; force = true)
    write_json(
        joinpath(RUN, "audit/figure3_reference.json"),
        Dict(
            "primitive_kets"=>length(names),
            "stored_MASH_matrix"=>false,
            "fc_source"=>"direct oscillator-correlation action; no production factor-cache input",
            "fc_dense_generator_max_error"=>fc_error,
            "psbr_dense_generator_max_error"=>rad_error,
            "coordinate_dense_projection_max_errors"=>coordinate_errors,
            "sigma_x"=>sx,
            "sigma_phi"=>sp,
            "wall_seconds"=>time()-started,
        ),
    )
    println(path)
end

if abspath(PROGRAM_FILE)==@__FILE__
    build_figure3_reference()
end
