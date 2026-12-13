"""
Encode one frame of `one_block` output as four UInt64 words per live trajectory.
The first word packs the midpoint/momentum-bin key and zero-based trajectory ID.
The other words preserve the Float64 bits of rho00, Re(rho01), Im(rho01).
Out-of-grid x midpoints are omitted. The per-trajectory trace is stored separately.
Neither the input archive nor its unnormalised electronic weights are modified.
"""
function compact_records(a::AbstractArray{Float64,3}, first::Int, frame::Int, config)
    out=config["grid"]
    nx=Int(out["nx"])::Int
    np=Int(out["nphi"])::Int
    x0=Float64(out["x_lo"])::Float64
    phi0=Float64(out["phi_lo"])::Float64
    xmax=Float64(out["x_hi"])::Float64
    dx=(xmax-x0)/(nx-1)
    dphi=2pi/np
    nqx=2nx-1
    nqp=2np
    npx=nqx
    npp=np
    buffer=Vector{UInt64}(undef, 4size(a, 3))
    used=0
    @inbounds for j in axes(a, 3)
        # Unilluminated trajectories have no optical contribution before their sampled insertion time.
        isnan(a[1, frame, j]) && continue
        qx=round(Int, (a[1, frame, j]-x0)/(dx/2))
        # Keep only tuning-coordinate midpoints inside the DVR reconstruction domain.
        0<=qx<nqx || continue
        qp=mod(round(Int, (a[2, frame, j]-phi0)/(dphi/2)), nqp)
        # Assign the periodic upper momentum edge to a valid momentum bin after rounding.
        px=min(floor(Int, mod(a[3, frame, j], 2pi/dx)*dx/(2pi)*npx), npx-1)
        pp=min(floor(Int, mod(a[4, frame, j], 2pi/dphi)*dphi/(2pi)*npp), npp-1)
        used+=1
        key=UInt32((qx*nqp+qp)*(npx*npp)+px*npp+pp)
        buffer[4used-3]=UInt64(key)|(UInt64(first+j-2)<<32)
        buffer[4used-2]=reinterpret(UInt64, a[5, frame, j])
        buffer[4used-1]=reinterpret(UInt64, a[7, frame, j])
        buffer[4used]=reinterpret(UInt64, a[8, frame, j])
    end
    resize!(buffer, 4used)
    buffer
end

# Each little-endian 32-byte MASH record carries two UInt32 indices (bin, trajectory) followed by
# Float64 rho00, Re01 and Im01. Recover rho11 from the per-trajectory trace. Quantum histories use
# column-major (state,state,frame) real/imaginary arrays with rho_times_fs.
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
        # Release the frame mappings before disposing of the consumed trajectory records.
        finalize(records)
        finalize(traces)
    end
end

# Stream one vibronic matrix at a time from the NPZ so an entire BR history need not fit in memory.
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
