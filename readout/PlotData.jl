"""
Compute the quantum yield and its sampling uncertainty from FC moments or radiative gain alone.
`s` has layout (observable,frame,gain/loss,sum/square-sum). `n` is Ntotal.
Returns moments, trans-S1/(cis-S0+trans-S1), its covariance-aware standard error,
and denominator diagnostics. An unresolved error does not hide the yield itself.
"""
function yield_statistics(s, n)

    means = s[1:7, :, 1, 1]/n
    # Clamp negative variance from floating-point cancellation before computing the standard error.
    variance = max.(0, (s[1:7, :, 1, 2]-n*means .^ 2)/(n*(n-1)))
    c, t = means[3, :], means[4, :]
    d = c+t
    covariance = (s[8, :, 1, 1]-n*c .* t)/(n*(n-1))
    ds = sqrt.(max.(0, variance[3, :]+variance[4, :]+2covariance))
    y = [den == 0 ? NaN : num/den for (num, den) in zip(t, d)]
    # If the conditioned-yield denominator is unresolved, retain the ratio and flag its delta-method
    # uncertainty as undefined.
    resolved = (d .> 0) .& (d .> 3ds)
    se = fill(NaN, length(d))
    se[resolved] = sqrt.(
        max.(
            0,
            ((c .^ 2 .* variance[4, :]+t .^ 2 .* variance[3, :]-2c .* t .* covariance) ./ d .^ 4)[resolved],
        ),
    )
    (; mean = means, se_mean = sqrt.(variance), y, se, resolved, den = d, den_se = ds)
end

const FIGURE10_STEM = "figure10_operator_discrepancy"

"""
Assemble the requested FC/radiation comparison records into NPZ and TSV plot data.
No dynamics, reconstruction or metric reevaluation occurs here. Returns the NPZ path.
"""
function prepare_figure10_plot(records_root, config_path, output_dir; stem = FIGURE10_STEM)
    config = read_json(config_path)
    payload = Dict{String,Any}()
    maximum_distance = 0.0
    mkpath(output_dir)
    tsv = IOBuffer()
    println(tsv, "case\ttime_fs\tMASH_B_N_radial_scale\tmethod\tMASH_method\tMASH_SBR\tmethod_SBR")
    for kind in ("fc", "rad")
        method = uppercase(first(quantum_methods(kind)))
        pairs = ("MASH_$method", "MASH_SBR", "$(method)_SBR")
        frames = Int.(config[kind]["frames"])
        records = [
            read_json(joinpath(records_root, kind, "frame_"*lpad(f, 3, '0')*".json")) for
            f in frames
        ]

        times = Float64[r["time_fs"] for r in records]
        curves = Dict(
            pair=>Float64[r["superfidelity_distances"][pair] for r in records] for
            pair in pairs
        )
        for (pair, values) in curves
            maximum_distance = max(maximum_distance, maximum(values))
            payload[kind*"_"*pair] = values
        end
        scale = Float64[
            r["superfidelity_metric"]["operators"]["MASH"]["B_N_radial_scale"] for r in records
        ]
        payload[kind*"_times_fs"], payload[kind*"_MASH_B_N_radial_scale"] = times, scale
        payload[kind*"_end_fs"] = [Float64(config[kind]["end_time_fs"])]
        for i in eachindex(records)
            println(
                tsv,
                join((kind, times[i], scale[i], method, (curves[p][i] for p in pairs)...), '\t'),
            )
        end
    end
    payload["y_limit"] = [max(1.02, 1.05maximum_distance)]
    target = joinpath(output_dir, stem*"_data.npz")
    npzwrite(target, payload)
    write(joinpath(output_dir, stem*"_data.tsv"), take!(tsv))
    target
end
