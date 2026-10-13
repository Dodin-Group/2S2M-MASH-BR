# Binary producer: scripts/mash_collect.jl, compact_records. On the supported
# little-endian platforms each record is UInt32 key, UInt32 trajectory, then
# Float64 rho00, Re01, Im01 (32 bytes). trace_weights.bin is one Float64 per
# trajectory, with rho11=trace-rho00. Arrays use Julia's column-major ordering.
# BR stores rho_re/rho_im as (state,state,frame), with rho_times_fs separately.
# Raw MASH operators are complex (state,state) NPY files, one per saved time.
"""One 32-byte record: finite-grid key, zero-based trajectory ID and three weights."""
struct CompactRecord
    key::UInt32
    trajectory::UInt32
    w00::Float64
    re01::Float64
    im01::Float64
end

"""Mapped frame records and invariant electronic traces indexed by trajectory ID."""
struct CollectedFrame
    records::Vector{CompactRecord}
    traces::Vector{Float64}
end

"""
Call `f(frame)` on read-only memory-mapped compact data, returning its result.
The callback must finish using the arrays before returning: mappings are released
even if it fails. This permits the caller to delete a successfully consumed frame.
"""
function with_frame(f, path, ntraj, expected_count)
    trace_path = joinpath(dirname(path), "trace_weights.bin")

    records = open(io -> Mmap.mmap(io, Vector{CompactRecord}, expected_count), path)
    traces = open(io -> Mmap.mmap(io, Vector{Float64}, ntraj), trace_path)
    try
        f(CollectedFrame(records, traces))
    finally
        # Mmap finalizers release mappings before their committed input is removed.
        finalize(records)
        finalize(traces)
    end
end

# NPZ 0.4 supplies the NPY parser and ZipFile streams. Read just one matrix
# slice at a time, without extracting or loading an entire BR trajectory.
struct MatrixStream{Z,R,I}
    archive::Z
    real_stream::R
    imag_stream::I
    times::Vector{Float64}
    dimension::Int
end

"""Open a single-pass iterator over (time_fs, ComplexF64 matrix) slices in a BR NPZ."""
function MatrixStream(path)
    archive = NPZ.ZipFile.Reader(path)
    try
        entry(name) = only(filter(f -> f.name == name * ".npy", archive.files))
        times = vec(Float64.(NPZ.npzreadarray(entry("rho_times_fs"))))

        real_stream, imag_stream = entry("rho_re"), entry("rho_im")
        rh = NPZ.readheader(real_stream)
        NPZ.readheader(imag_stream)

        shape = size(rh)

        MatrixStream(archive, real_stream, imag_stream, times, shape[1])
    catch
        close(archive)
        rethrow()
    end
end

Base.close(s::MatrixStream) = close(s.archive)
Base.length(s::MatrixStream) = length(s.times)
function Base.iterate(s::MatrixStream, i = 1)
    i > length(s) && return nothing
    re = read!(s.real_stream, Matrix{Float64}(undef, s.dimension, s.dimension))
    im = read!(s.imag_stream, similar(re))
    ((s.times[i], complex.(re, im)), i + 1)
end

"""Call `f(streams...)` and close every archive, including on partial-open failure."""
function with_matrix_streams(f, paths...)
    streams = MatrixStream[]
    try
        for path in paths
            push!(streams, MatrixStream(path))
        end
        f(streams...)
    finally
        foreach(close, streams)
    end
end
