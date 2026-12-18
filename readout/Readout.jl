module Readout

using FFTW, LinearAlgebra, Mmap, NPZ, JSON3, TOML

using ..TwoStateTwoMode, ..Bath
using ..Launch: radiative_bloch
using ..Bath: figure6_mannouch_source

# BR and PSBR retain the full phonon tensor. Only PSBR adds the partial-secular radiation term.
quantum_methods(kind) = kind == "fc" ? ("br", "sbr") : ("psbr", "sbr")
quantum_files(raw, kind) = map(m -> joinpath(raw, "$(kind)_$(m).npz"), quantum_methods(kind))

include("frame_io.jl")
include("binned_wigner.jl")
include("launch_control.jl")
include("wigner_slice.jl")
include("torsion.jl")
include("superfidelity_metric.jl")
include("PlotData.jl")
include("OperatorAction.jl")

export CompactRecord,
    CollectedFrame, compact_records,
    with_frame,
    MatrixStream,
    with_matrix_streams,
    GridWigner,
    BinnedReadout,
    reconstruct!, reconstruct_controlled!,
    ci_vectors, ci_kernel,
    evaluate_superfidelity_metric,
    write_json,
    read_json,
    yield_statistics,
    prepare_figure10_plot,
    prepare_figure6_plot,
    compute_figure6_operators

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
