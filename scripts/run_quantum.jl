# File orchestration for the molecular basis and BR calculations.
# Physics constructors live at the package root. quantum/src holds the engines.
using MashBR: TwoStateTwoMode, Bath, Launch
using .TwoStateTwoMode, MashBR.Settings, .Bath, .Launch
using .Bath: PollardFriesner, LawsonDriver
using LinearAlgebra, Mmap, NPZ, JSON3, Dates
const BASE=dirname(@__DIR__)
const RUN=get(ENV, "MASH_BR_RUN_ROOT", BASE)

"""Locations of the basis, factor, raw, derived and figure products for one run."""
struct RunPaths
    root::String
    basis_dir::String
    factors_dir::String
    raw_dir::String
    derived_dir::String
    figures_dir::String
    dynamic_basis::String
    structural_basis::String
    br_factors::String
end

"""Return standard paths below root/paper without reading or creating files."""
function run_paths(root::AbstractString)
    paper = joinpath(abspath(root), "paper")
    basis = joinpath(paper, "basis")
    factors = joinpath(paper, "factors")
    RunPaths(
        paper,
        basis,
        factors,
        joinpath(paper, "raw"),
        joinpath(paper, "derived"),
        joinpath(paper, "figures"),
        joinpath(basis, "dynamics.npz"),
        joinpath(basis, "structure.npz"),
        joinpath(factors, "phonon_br.npz"),
    )
end

"""Create the output directories and return paths without inspecting files."""
function ensure_run_directories(paths::RunPaths)
    for path in (
        paths.root,
        paths.basis_dir,
        paths.factors_dir,
        paths.raw_dir,
        paths.derived_dir,
        paths.figures_dir,
    )
        mkpath(path)
    end
    paths
end

encode_string(value::AbstractString) = Vector{UInt8}(codeunits(value))
scalar(payload::AbstractDict, key::AbstractString) = only(vec(payload[key]))

"""Load eigenvectors, energies, grids and construction diagnostics from a basis NPZ."""
function load_vibronic_basis(path::AbstractString)
    p = NPZ.npzread(path)
    next = scalar(p, "next_relative_energy_ev")
    VibronicBasis(
        Int(scalar(p, "Nx")),
        Int(scalar(p, "Nphi")),
        vec(p["x"]),
        vec(p["phi"]),
        scalar(p, "dx"),
        scalar(p, "dphi"),
        vec(p["eps"]),
        p["vecs"],
        scalar(p, "parity_code")==1 ? :positive : :all,
        scalar(p, "ground_energy_ev"),
        scalar(p, "maximum_eigen_residual"),
        scalar(p, "orthogonality_max_error"),
        isnan(next) ? nothing : next,
    )
end

"""Load named numerical factor fields without rebuilding derived blocks."""
function load_br_factor_cache(path::AbstractString)
    payload = NPZ.npzread(path)
    BRFactorCache((payload[string(f)] for f in fieldnames(BRFactorCache))...)
end

"""Write a complete NPZ before renaming it to path and return the committed path."""
function atomic_npzwrite(path::AbstractString, payload::AbstractDict)
    mkpath(dirname(path))
    temporary = path * ".tmp.npz"
    NPZ.npzwrite(temporary, payload)
    mv(temporary, path; force = true)
    path
end

"""
Compute and write the BR factors for the dynamical basis.
"""
function build_br_factors(
    config::StudyConfig = paper_config();
    output_root::AbstractString = joinpath(PACKAGE_ROOT, "output"),
)
    paths = ensure_run_directories(run_paths(output_root))
    destination = paths.br_factors
    basis = load_vibronic_basis(paths.dynamic_basis)
    payload = br_factor_payload(config, basis)
    atomic_npzwrite(destination, payload)
    return destination
end
"""Only the all-parity structural DVR. Figure 1 needs no bath factors or dynamics."""
function build_structural_basis(config::StudyConfig; output_root)
    paths = ensure_run_directories(run_paths(output_root))
    basis = compute_structural_basis(config)
    atomic_npzwrite(paths.structural_basis, basis_payload(config, basis; purpose = "structure"))
end

"""Solve only the dynamics sector, or reuse the structural solve requested by Figure 1."""
function build_dynamic_basis(config::StudyConfig; output_root, from_structure::Bool = false)
    paths = ensure_run_directories(run_paths(output_root))
    basis =
        from_structure ? derive_dynamic_basis(config, load_vibronic_basis(paths.structural_basis)) :
        compute_dynamic_basis(config)
    atomic_npzwrite(paths.dynamic_basis, basis_payload(config, basis; purpose = "dynamics"))
end

# Coordinate/population fields shared by absolute states and radiative responses.
function _allocate_quantum_fields(basis::VibronicBasis, schedule::TimeSchedule)
    nframes = length(schedule.saved_steps)
    nstates = length(basis.energies)
    return (
        density = zeros(Float64, 2, basis.nx, basis.nphi, nframes),
        populations = zeros(Float64, 2, nframes),
        retained = zeros(Float64, nstates, nframes),
    )
end

function _allocate_quantum_output(basis::VibronicBasis, schedule::TimeSchedule, config::StudyConfig)
    nstates = length(basis.energies)
    # Coordinate snapshots include requested off-cadence times. Figure 5 keeps
    # its common regular operator schedule, identical for BR and MASH.
    operator_schedule = time_schedule(
        last(schedule.times_fs),
        config.dynamics.frame_spacing_fs,
        config.dynamics.time_step_fs,
    )
    operator_frames =
        [get(operator_schedule.step_to_frame, step, 0) for step in schedule.saved_steps]
    archive = get(ENV, "MASH_BR_OPERATORS", "1")=="1"
    scratch = ""
    re = im = nothing
    if archive
        # Disk-backed real/imaginary streams avoid keeping an entire operator
        # history plus two NPZ conversion copies in RAM on long custom runs.
        parent=joinpath(get(ENV, "MASH_BR_RUN_ROOT", PACKAGE_ROOT), "output/temporary/br")
        mkpath(parent)
        scratch=mktempdir(parent)
        shape=(nstates, nstates, length(operator_schedule.saved_steps))
        re=open(io->Mmap.mmap(io, Array{Float64,3}, shape), joinpath(scratch, "real.bin"), "w+")
        im=open(io->Mmap.mmap(io, Array{Float64,3}, shape), joinpath(scratch, "imag.bin"), "w+")
    end
    return merge(
        _allocate_quantum_fields(basis, schedule),
        (; re, im, scratch, operator_schedule, operator_frames),
    )
end

function _record_quantum_matrix!(output, rho, frame)
    output.re===nothing && return
    frame = output.operator_frames[frame]
    frame == 0 && return
    output.re[:, :, frame].=real.(rho)
    output.im[:, :, frame].=imag.(rho)
end

function _release_quantum_output!(output)
    output.re===nothing && return
    finalize(output.re)
    finalize(output.im)
    rm(output.scratch; recursive = true)
end

# Record one coordinate frame from its retained-basis density matrix.
function _record_quantum_coordinate!(output, basis::VibronicBasis, rho, frame::Int)
    density = reconstruct_sheet_density(basis, rho)
    output.density[:, :, :, frame] .= density
    output.populations[:, frame] .= sheet_populations(density, basis.dx, basis.dphi)
    output.retained[:, frame] .= real.(diag(rho))
    return nothing
end

# Write one BR calculation's NPZ output: densities, populations, density
# matrices (real/imag split for NPZ), quantum yields, grids, schedule and
# integrator description. Radiation additionally stores the response,
# conditioned excited density and optical rates.
function _save_quantum_result(
    path::AbstractString,
    config::StudyConfig,
    method::Symbol,
    preparation::Symbol,
    schedule::TimeSchedule,
    output;
    response = nothing,
    conditional = nothing,
    radiative = nothing,
)
    yields = quantum_yield_curve(
        conditional === nothing ? output.density : conditional,
        collect(range(config.grid.x_lo, config.grid.x_hi; length = config.grid.nx)),
        collect(range(config.grid.phi_lo, config.grid.phi_hi; length = config.grid.nphi + 1))[1:(end-1)],
    )
    payload = Dict{String,Any}(
        "schema_version" => Int64[1],
        "method" => encode_string(uppercase(String(method))),
        "preparation" => encode_string(String(preparation)),
        "times_fs" => schedule.times_fs,
        "snap_steps" => Int64.(schedule.saved_steps),
        "rho_times_fs" => output.operator_schedule.times_fs,
        "rho_steps" => Int64.(output.operator_schedule.saved_steps),
        "rho_2d" => output.density,
        "sheet_populations" => output.populations,
        "retained_populations" => output.retained,
        "quantum_yield" => yields,
        "x_grid" => collect(range(config.grid.x_lo, config.grid.x_hi; length = config.grid.nx)),
        "phi_grid" => collect(
            range(config.grid.phi_lo, config.grid.phi_hi; length = config.grid.nphi + 1),
        )[1:(end-1)],
        "time_step_native" => Float64[schedule.dt_native],
        "time_step_fs" => Float64[schedule.dt_fs],
        "density_matrix_integrator" => encode_string(
            method == :psbr ? "fourth-order Lawson" : "secular population propagation",
        ),
        "selected_full_space_indices_1based" => Int64.(1:size(output.retained, 1)),
    )
    if output.re!==nothing
        payload["rho_re"]=output.re
        payload["rho_im"]=output.im
    end
    if response !== nothing
        payload["rho_2d_radiative_response"] = response.density
        payload["sheet_populations_radiative_response"] = response.populations
        payload["retained_populations_radiative_response"] = response.retained
        payload["radiative_response_definition"] = encode_string(
            "single phonon-plus-radiation propagation minus the exactly stationary retained ground state",
        )
    end
    if conditional !== nothing
        payload["rho_2d_conditional_excited"] = conditional
    end
    if radiative !== nothing
        metadata = radiative_metadata(radiative)
        payload["n_radiative_transitions"] = Int64[metadata.n_bright]
        payload["radiative_pump_rate_sum_hbar_ev"] = Float64[metadata.radiative_pump_rate_sum]
        payload["radiative_gamma_rate_sum_hbar_ev"] = Float64[metadata.radiative_gamma_rate_sum]
        payload["radiative_dipole_geometry"] = encode_string(metadata.radiative_dipole_geometry)
    end
    try
        atomic_npzwrite(path, payload)
    finally
        _release_quantum_output!(output)
    end
    return path
end

# FC SBR: populations under the cached rate matrix, then
# density matrices at the saved steps by attaching the analytically decayed
# initial coherences (secular approximation).
function _run_fc_sbr(config, basis, factors, schedule)
    launch = fc_initial_density(config, basis)
    output = _allocate_quantum_output(basis, schedule, config)
    requested = schedule.saved_steps
    lookup = schedule.step_to_frame
    saved = Vector{Vector{Float64}}(undef, length(requested))
    PollardFriesner.propagate_population!(
        copy(launch.p),
        copy(factors.W_rate);
        dt = schedule.dt_native,
        nt = schedule.nsteps,
        snap_index = lookup,
        snapshot_callback = (index, step, p) -> (saved[index] = copy(p)),
    )
    operators = factorized_operators(factors)
    coefficients = PollardFriesner.secular_coherence_coefficients(operators)
    rho = similar(launch.rho)
    for (index, step) in enumerate(requested)
        p = saved[index]
        PollardFriesner.fill_coherent_secular_density_matrix!(
            rho,
            launch.rho,
            coefficients,
            step * schedule.dt_native,
            p,
        )
        _record_quantum_coordinate!(output, basis, rho, index)
        _record_quantum_matrix!(output, rho, index)
    end
    return output
end

# FC PSBR: the full density matrix with the factorised BR
# right-hand side under fourth-order Lawson.
function _run_fc_psbr(config, basis, factors, schedule)
    launch = fc_initial_density(config, basis)
    output = _allocate_quantum_output(basis, schedule, config)
    operators = factorized_operators(factors)
    workspace = PollardFriesner.BRWorkspace(length(basis.energies))
    rhs! = (drho, rho) -> PollardFriesner.apply_factorized_br_rhs!(drho, rho, operators, workspace)
    lookup = schedule.step_to_frame
    callback = function (index, step, rho)
        _record_quantum_coordinate!(output, basis, rho, index)
        _record_quantum_matrix!(output, rho, index)
    end
    LawsonDriver.propagate_density_matrix_lawson!(
        copy(launch.rho),
        rhs!,
        operators.omega;
        dt = schedule.dt_native,
        nt = schedule.nsteps,
        snap_index = lookup,
        snapshot_callback = callback,
    )
    return output
end

"""
Run one Franck-Condon BR calculation (:sbr or :psbr) and write
fc_<method>.npz. Inputs come from the basis/factors stage in output_root.
"""
function run_fc_quantum(
    config::StudyConfig = paper_config(),
    method::Symbol = :psbr;
    output_root::AbstractString = joinpath(PACKAGE_ROOT, "output"),
)

    paths = ensure_run_directories(run_paths(output_root))
    destination = joinpath(paths.raw_dir, "fc_$(method).npz")
    basis = load_vibronic_basis(paths.dynamic_basis)
    factors = load_br_factor_cache(paths.br_factors)
    schedule = time_schedule(
        config.dynamics.fc_end_fs,
        config.dynamics.frame_spacing_fs,
        config.dynamics.time_step_fs;
        snapshots = config.figures.fc_snapshots_fs,
    )
    output =
        method == :sbr ? _run_fc_sbr(config, basis, factors, schedule) :
        _run_fc_psbr(config, basis, factors, schedule)
    _save_quantum_result(destination, config, method, :franck_condon, schedule, output)
    return destination
end

# Record one incoherent-radiation frame as the full state, the response
# (state minus stationary optical-ground projector), and the trace-normalised
# excited block. The response supplies Figure 4 maps and the excited block its yield.
function _record_ground_quantum!(
    output,
    response,
    conditional,
    basis,
    rho,
    ground_rho,
    ground_density,
    frame,
    ground_index,
)
    absolute = reconstruct_sheet_density(basis, rho)
    output.density[:, :, :, frame] .= absolute
    output.populations[:, frame] .= sheet_populations(absolute, basis.dx, basis.dphi)
    output.retained[:, frame] .= real.(diag(rho))
    response_density = absolute .- ground_density
    response.density[:, :, :, frame] .= response_density
    response.populations[:, frame] .= sheet_populations(response_density, basis.dx, basis.dphi)
    response.retained[:, frame] .= real.(diag(rho) .- diag(ground_rho))

    excited = copy(rho)
    excited[ground_index, :] .= 0
    excited[:, ground_index] .= 0
    promoted = real(tr(excited))
    # Before any excitation there is no conditional excited state to normalise.
    if promoted > 0
        excited ./= promoted
        conditional[:, :, :, frame] .= reconstruct_sheet_density(basis, excited)
    end
    return nothing
end

# Radiative SBR: populations under the excited-manifold phonon rates plus
# independent optical-transition rates. Density matrices
# are the population diagonals (the initial state has no coherences).
function _run_ground_sbr(config, basis, factors, radiative, schedule)
    ground_index = config.radiation.ground_index
    launch = ground_initial_density(basis, ground_index)
    # The ground reference is stationary: transform it once, not once per frame.
    ground_density = reconstruct_sheet_density(basis, Diagonal(launch.p))
    output = _allocate_quantum_output(basis, schedule, config)
    response = _allocate_quantum_fields(basis, schedule)
    conditional = zeros(Float64, size(output.density))
    W = copy(factors.W_rate)
    Bath.add_radiative_rates!(W, radiative)
    requested = schedule.saved_steps
    lookup = schedule.step_to_frame
    saved = Vector{Vector{Float64}}(undef, length(requested))
    PollardFriesner.propagate_population!(
        copy(launch.p),
        W;
        dt = schedule.dt_native,
        nt = schedule.nsteps,
        snap_index = lookup,
        snapshot_callback = (index, _, p) -> (saved[index] = copy(p)),
    )
    for index in eachindex(requested)
        p = saved[index]
        # Preserve diagonal structure for coordinate readout. Only the saved
        # Figure 5 operator buffer needs the full matrix representation.
        rho = Diagonal(p)
        _record_ground_quantum!(
            output,
            response,
            conditional,
            basis,
            rho,
            launch.rho,
            ground_density,
            index,
            ground_index,
        )
        _record_quantum_matrix!(output, rho, index)
    end
    return output, response, conditional
end

# Radiative PSBR: the full density matrix under the
# excited-manifold phonon generator plus the parallel-dipole radiative
# Lindblad terms, integrated with fourth-order Lawson.
function _run_ground_psbr(config, basis, factors, radiative, schedule)
    ground_index = config.radiation.ground_index
    launch = ground_initial_density(basis, ground_index)
    ground_density = reconstruct_sheet_density(basis, Diagonal(launch.p))
    output = _allocate_quantum_output(basis, schedule, config)
    response = _allocate_quantum_fields(basis, schedule)
    conditional = zeros(Float64, size(output.density))
    operators = factorized_operators(factors)
    br_workspace = PollardFriesner.BRWorkspace(length(basis.energies))
    rad_workspace = Bath.RadiativeWorkspace(length(basis.energies), radiative.n_bright)
    rhs! = function (drho, rho)
        PollardFriesner.apply_factorized_br_rhs!(drho, rho, operators, br_workspace)
        Bath.apply_radiative_rhs!(drho, rho, radiative, rad_workspace)
        return nothing
    end
    lookup = schedule.step_to_frame
    callback = function (index, step, rho)
        _record_ground_quantum!(
            output,
            response,
            conditional,
            basis,
            rho,
            launch.rho,
            ground_density,
            index,
            ground_index,
        )
        _record_quantum_matrix!(output, rho, index)
    end
    LawsonDriver.propagate_density_matrix_lawson!(
        copy(launch.rho),
        rhs!,
        operators.omega;
        dt = schedule.dt_native,
        nt = schedule.nsteps,
        snap_index = lookup,
        snapshot_callback = callback,
    )
    return output, response, conditional
end

"""
Run one incoherent-radiation BR calculation (:sbr or :psbr) and write
rad_<method>.npz. Both methods share the Einstein rates.
PSBR uses collective source terms and SBR independent transition channels.
Phonons are restricted to the excited manifold. Return the saved output path.
"""
function run_rad_quantum(
    config::StudyConfig = paper_config(),
    method::Symbol = :psbr;
    output_root::AbstractString = joinpath(PACKAGE_ROOT, "output"),
)

    paths = ensure_run_directories(run_paths(output_root))
    destination = joinpath(paths.raw_dir, "rad_$(method).npz")
    basis = load_vibronic_basis(paths.dynamic_basis)
    original_factors = load_br_factor_cache(paths.br_factors)
    factors = excited_manifold_factors(original_factors, config.radiation.ground_index)

    radiative =
        radiative_br_bath(config, basis; geometry = method == :sbr ? :orthogonal : :parallel)
    schedule = time_schedule(
        config.dynamics.rad_end_fs,
        config.dynamics.frame_spacing_fs,
        config.dynamics.time_step_fs;
        snapshots = config.figures.rad_snapshots_fs,
    )
    output, response, conditional =
        method == :sbr ? _run_ground_sbr(config, basis, factors, radiative, schedule) :
        _run_ground_psbr(config, basis, factors, radiative, schedule)
    _save_quantum_result(
        destination,
        config,
        method,
        :ground_radiative,
        schedule,
        output;
        response = response,
        conditional = conditional,
        radiative = radiative,
    )
    return destination
end

"Write the Figure 1 renderer input NPZ from the structural basis."
function prepare_figure1_plot_data(
    config::StudyConfig = paper_config();
    output_root::AbstractString = joinpath(PACKAGE_ROOT, "output"),
)
    paths = ensure_run_directories(run_paths(output_root))
    source = paths.structural_basis
    destination = joinpath(paths.derived_dir, "figure1_plot_data.npz")

    basis = load_vibronic_basis(source)

    payload = figure1_plot_payload(config, basis)
    atomic_npzwrite(destination, payload)
    return destination
end


function main(args = ARGS)
    BLAS.set_num_threads(Threads.nthreads())
    config=paper_config()
    root=joinpath(RUN, "output")
    stage=only(args)
    started=time()
    method_seconds=Dict{String,Float64}()
    if stage=="structure"
        build_structural_basis(config; output_root = root)
    elseif stage=="dynamics"
        build_dynamic_basis(config; output_root = root)
    elseif stage=="dynamics-from-structure"
        build_dynamic_basis(config; output_root = root, from_structure = true)
    elseif stage=="factors"
        build_br_factors(config; output_root = root)
    elseif stage in ("fc", "rad")
        for method in (:sbr, :psbr)
            f=stage=="fc" ? run_fc_quantum : run_rad_quantum
            method_started=time()
            f(config, method; output_root = root)
            method_seconds[string(method)]=time()-method_started
            println(
                uppercase(string(method)),
                " including setup/readout/write: ",
                round(method_seconds[string(method)]; digits = 2),
                " s",
            )
            flush(stdout)
        end
    elseif stage=="figure1-data"
        prepare_figure1_plot_data(config; output_root = root)
    else
        error("Unknown quantum stage: $stage")
    end
    mkpath(joinpath(RUN, "audit"))
    open(joinpath(RUN, "audit/timing_quantum_$(stage).json"), "w") do io
        JSON3.pretty(
            io,
            Dict(
                "stage"=>stage,
                "wall_seconds"=>time()-started,
                "finished_utc"=>string(now(UTC)),
                "BLAS_threads"=>BLAS.get_num_threads(),
                "julia_threads"=>Threads.nthreads(),
                "method_seconds"=>method_seconds,
            ),
        )
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    main()
end
