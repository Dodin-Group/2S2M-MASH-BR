"""Read the same settings schema for MASH, BR and the figure workflows."""
module Settings
using TOML
export load_settings, saved_times

settings_path() = get(ENV, "MASH_BR_SETTINGS", joinpath(@__DIR__, "settings.toml"))

"""Stored times include an endpoint even when it is not a multiple of the cadence."""
saved_times(finish, spacing; snapshots = Float64[]) =
    sort!(unique!(vcat(collect(0:spacing:finish), finish, snapshots)))


# Physical constants and typed run settings.
# Energies are in eV throughout, so hbar/eV is the native time unit and
# HBAR_EV_FS converts native times to femtoseconds.

const HBAR_EV_FS = 0.6582119569        # hbar in eV * fs
const KB_EV_K = 8.617333262e-5         # Boltzmann constant in eV / K


const HBAR_EV_S = 6.582119569e-16
const HBAR_J_S = 1.054571817e-34
const ELEMENTARY_CHARGE_C = 1.602176634e-19
const EPS0_SI = 8.8541878128e-12
const SPEED_OF_LIGHT = 299792458.0
const DEBYE_C_M = 3.33564e-30
export HBAR_EV_S, HBAR_J_S, ELEMENTARY_CHARGE_C, EPS0_SI, SPEED_OF_LIGHT, DEBYE_C_M

const PACKAGE_ROOT = @__DIR__

# Typed views of the shared settings. Paper defaults live only in settings.toml.
# Field names are identical in the file, BR and MASH.
Base.@kwdef struct ModelParameters
    E0::Float64
    E1::Float64
    W0::Float64
    W1::Float64
    omega_x::Float64
    kappa::Float64
    lambda::Float64
    inverse_mass_x::Float64
    inverse_mass_phi::Float64
end

Base.@kwdef struct GridParameters
    nx::Int
    nphi::Int
    x_lo::Float64
    x_hi::Float64
    phi_lo::Float64
    phi_hi::Float64
end

Base.@kwdef struct BasisParameters
    energy_cutoff_ev::Float64
    expected_states::Int
    structural_states::Int
end

Base.@kwdef struct PhononParameters
    temperature_K::Float64
    eta_x::Float64
    eta_phi::Float64
    omega_c_x::Float64
    omega_c_phi::Float64
    maximum_x::Float64
    maximum_phi::Float64
    modes_per_channel::Int
end

Base.@kwdef struct RadiationParameters
    dipole_debye::Float64
    photon_occupation::Float64
    intensity_scale::Float64
    ground_index::Int
end

Base.@kwdef struct DynamicsParameters
    time_step_fs::Float64
    frame_spacing_fs::Float64
    fc_end_fs::Float64
    rad_end_fs::Float64
end

Base.@kwdef struct RunParameters
    trajectories::Int
    threads::Int
end

Base.@kwdef struct FigureParameters
    fc_snapshots_fs::Vector{Float64}
    rad_snapshots_fs::Vector{Float64}
end

Base.@kwdef struct StudyConfig
    model::ModelParameters
    grid::GridParameters
    basis::BasisParameters
    phonon::PhononParameters
    radiation::RadiationParameters
    dynamics::DynamicsParameters
    run::RunParameters
    figures::FigureParameters
end

paper_config() = load_config(settings_path())

function load_config(path::AbstractString)
    raw = TOML.parsefile(path)
    if get(get(raw, "run", Dict()), "threads", nothing) == "auto"
        raw["run"]["threads"] = min(8, Sys.CPU_THREADS)
    end
    config_from_dict(raw)
end

"""Validate every section before a costly stage can start, then construct typed settings."""
function config_from_dict(raw::AbstractDict)
    sections = ("model", "grid", "basis", "phonon", "radiation", "dynamics", "run", "figures")
    types = (
        ModelParameters,
        GridParameters,
        BasisParameters,
        PhononParameters,
        RadiationParameters,
        DynamicsParameters,
        RunParameters,
        FigureParameters,
    )
    # Unknown or missing fields usually indicate a misspelling, not a new model.
    Set(keys(raw)) == Set(sections) ||
        error("Settings must contain exactly: $(join(sections, ", "))")
    values = map(sections, types) do key, T
        fields = string.(fieldnames(T))
        Set(keys(raw[key])) == Set(fields) ||
            error("Settings [$key] must contain exactly: $(join(fields, ", "))")
        T(; (f => raw[key][string(f)] for f in fieldnames(T))...)
    end
    StudyConfig(values...)
end

"""Dictionary view for orchestration and file metadata, validated by the typed loader."""
function load_settings(path::AbstractString = settings_path())
    config = load_config(path)
    Dict(
        string(section) => Dict(
            string(field) => getfield(getfield(config, section), field) for
            field in fieldnames(typeof(getfield(config, section)))
        ) for section in fieldnames(StudyConfig)
    )
end

# Time discretisation shared by every dynamical route. The physical
# outer integration step (dt_fs, 1 fs in production) and the stored-frame
# cadence (frame_spacing_fs) are independent. Both the cadence and endpoint
# must lie exactly on the integration lattice.

"""
One propagation schedule: native (hbar/eV) and fs time steps, total step
count, sorted saved step numbers, their times in fs, and a step -> frame
lookup for snapshot callbacks.
"""
struct TimeSchedule
    dt_native::Float64
    dt_fs::Float64
    nsteps::Int
    saved_steps::Vector{Int}
    times_fs::Vector{Float64}
    step_to_frame::Dict{Int,Int}
end

"""
Schedule for one preparation: end_fs / time_step_fs steps, saved at multiples
of frame_spacing_fs plus the final time even if it is off the regular cadence.
"""
function time_schedule(
    end_fs::Real,
    frame_spacing_fs::Real,
    time_step_fs::Real;
    snapshots = Float64[],
)

    dt_fs = Float64(time_step_fs)
    # Invalid intervals or out-of-range snapshots would leave unrecorded frames.
    isfinite(dt_fs) &&
    dt_fs > 0 &&
    isfinite(frame_spacing_fs) &&
    frame_spacing_fs > 0 &&
    isfinite(end_fs) &&
    end_fs >= 0 || error("Invalid propagation interval or saved cadence")
    all(t -> isfinite(t) && 0 <= t <= end_fs, snapshots) ||
        error("Snapshot outside propagation interval")
    dt_native = dt_fs / HBAR_EV_FS
    end_ratio = Float64(end_fs) / dt_fs

    nsteps = round(Int, end_ratio)
    times = saved_times(Float64(end_fs), Float64(frame_spacing_fs); snapshots)
    # Rounding a requested time off the integration lattice would mislabel a frame.
    all(t -> isapprox(t / dt_fs, round(t / dt_fs); atol = 1e-10, rtol = 0), times) ||
        error("Saved times must lie on the integration lattice")
    steps = round.(Int, times ./ dt_fs)
    times = steps .* dt_fs
    mapping = Dict(step => i for (i, step) in enumerate(steps))
    return TimeSchedule(dt_native, dt_fs, nsteps, steps, times, mapping)
end

export HBAR_EV_FS,
    KB_EV_K,
    PACKAGE_ROOT,
    ModelParameters,
    GridParameters,
    BasisParameters,
    PhononParameters,
    RadiationParameters,
    DynamicsParameters,
    StudyConfig,
    paper_config,
    load_config,
    config_from_dict,
    RunParameters,
    FigureParameters,
    TimeSchedule,
    time_schedule
end
