# Figure S2. Resolve both parities on the extended reference grid.
include("common.jl")

function optical_spectrum(config)
    basis = TwoStateTwoMode.compute_structural_basis(config)
    parity = TwoStateTwoMode.parity_expectations(config, basis)
    maximum(abs, abs.(parity) .- 1) < TwoStateTwoMode.PARITY_PURITY_TOLERANCE ||
        error("Unresolved reflection parity")
    psi0, psi1 = TwoStateTwoMode.sheet_wavefunctions(basis)
    # The Condon operator exchanges both electronic sheets.
    strengths = [abs2(Bath._transition_overlap((; psi0, psi1), 1, k))
                 for k in eachindex(basis.energies)]
    return Dict(
        "energies" => basis.energies .- basis.ground_energy,
        "parity" => parity,
        "strengths" => strengths,
        "cutoff" => [config.basis.energy_cutoff_ev],
        "ev_to_cm" => [TwoStateTwoMode.EV_TO_WAVENUMBER_MANUSCRIPT],
    )
end

function cutoff_validation()
    settings = load_settings()
    config = config_from_dict(settings)
    BLAS.set_num_threads(config.run.threads)
    # Include the first omitted level so the nominal and retained cutoffs can be compared.
    production = positive_levels(config, config.grid.nx, config.grid.nphi,
                                 config.basis.expected_states + 1)
    settings["grid"]["nx"] = 48
    settings["grid"]["nphi"] = 240
    settings["basis"]["structural_states"] = 3113
    data = optical_spectrum(config_from_dict(settings))
    data["production"] = production
    return data
end

if abspath(PROGRAM_FILE) == @__FILE__
    save_data("s2", cutoff_validation())
end
