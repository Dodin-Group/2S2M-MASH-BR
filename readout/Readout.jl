module Readout

using FFTW, LinearAlgebra, Mmap, NPZ, JSON3, TOML

using ..TwoStateTwoMode, ..Bath
using ..Bath: figure3_mannouch_source

# Prefer current names when reading results from a saved run.
function saved_input(dir, name, previous)
    path = joinpath(dir, name)
    older = joinpath(dir, previous)
    return !ispath(path) && ispath(older) ? older : path
end

function quantum_input(raw, kind, method)
    if kind == "fc" && method in ("br", "psbr")
        return saved_input(raw, "fc_br.npz", "fc_psbr.npz")
    end
    return joinpath(raw, "$(kind)_$(method).npz")
end

include("frame_io.jl")
include("binned_wigner.jl")
include("wigner_slice.jl")
include("superfidelity_metric.jl")
include("PlotData.jl")
include("OperatorAction.jl")

export CompactRecord,
    CollectedFrame,
    with_frame,
    MatrixStream,
    with_matrix_streams,
    GridWigner,
    BinnedReadout,
    reconstruct!,
    ci_vectors, ci_kernel,
    evaluate_superfidelity_metric,
    write_json,
    read_json,
    yield_statistics,
    prepare_figure5_plot,
    prepare_figure3_plot,
    compute_figure3_operators

read_json(path) = JSON3.read(read(path, String), Dict{String,Any})
function write_json(path, value)
    mkpath(dirname(path))
    temporary = path * ".tmp"
    open(temporary, "w") do io
        JSON3.pretty(io, value)
        println(io)
    end
    mv(temporary, path; force = true)
end

end
