using LinearAlgebra, NPZ
using MashBR: Bath, TwoStateTwoMode
using MashBR.Settings

function save_data(name, data)
    root = get(ENV, "MASH_BR_RUN_ROOT", PACKAGE_ROOT)
    path = joinpath(root, "output", "paper", "derived", name * ".npz")
    mkpath(dirname(path))
    npzwrite(path, data)
    println(path)
end

# S2 and S3 need the energies of the positive reflection sector only for the
# production grid. For S3 the same projection applies to every comparison grid.
function positive_levels(config, nx, nphi, count)
    grid = config.grid
    model = TwoStateTwoMode.build_hamiltonian_2S2M(
        Nx = nx, Nphi = nphi, x_range = (grid.x_lo, grid.x_hi),
        params = TwoStateTwoMode.model_params(config),
    )
    permutation = TwoStateTwoMode.vibronic_reflection_permutation(
        nx, model.phi, grid.phi_lo, grid.phi_hi,
    )
    plus = TwoStateTwoMode.Basis.parity_sector_transforms(permutation).plus
    block = Symmetric(Matrix(plus' * model.H * plus))
    levels = eigvals!(block, 1:count)
    return levels .- first(levels)
end
