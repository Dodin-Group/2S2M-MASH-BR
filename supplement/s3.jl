# Figure S3. Compare 2,000 positive-parity levels on each DVR grid.
include("common.jl")

function grid_convergence(config)
    BLAS.set_num_threads(config.run.threads)
    nx = [12:4:36; 75]
    nphi = [60:30:360; 380]
    # The last column in each sweep is its finer reference spectrum.
    function spectrum(x, phi)
        println("Positive parity, ", x, " × ", phi)
        energies = positive_levels(config, x, phi, 2000)
        GC.gc()  # Release the dense Hamiltonian before allocating the next grid.
        return energies
    end
    x_sweep = hcat([spectrum(n, 240) for n in nx]...)
    phi_sweep = hcat([spectrum(48, n) for n in nphi]...)
    selected = [config.grid.nx, config.grid.nphi]
    production = spectrum(selected...)
    return Dict("nx" => nx, "nphi" => nphi, "x_sweep" => x_sweep, "phi_sweep" => phi_sweep,
                "selected" => selected, "edge" => [production[config.basis.expected_states]],
                "cutoff" => [config.basis.energy_cutoff_ev])
end

if abspath(PROGRAM_FILE) == @__FILE__
    save_data("s3", grid_convergence(paper_config()))
end
