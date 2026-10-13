"""
Convert raw ensemble moments to gain-branch yields and sampling uncertainties.
`s` has layout (observable,frame,gain/loss,sum/square-sum). `n` is Ntotal.
Returns moments, trans-S1/(cis-S0+trans-S1), its covariance-aware standard error,
and denominator diagnostics. An unresolved error does not hide the yield itself.
"""
function yield_statistics(s, n)

    means = s[1:7, :, 1, 1]/n
    # Sample variances can be slightly negative after subtracting nearly equal
    # moment sums. Clip that roundoff before taking square roots.
    variance = max.(0, (s[1:7, :, 1, 2]-n*means .^ 2)/(n*(n-1)))
    c, t = means[3, :], means[4, :]
    d = c+t
    covariance = (s[8, :, 1, 1]-n*c .* t)/(n*(n-1))
    ds = sqrt.(max.(0, variance[3, :]+variance[4, :]+2covariance))
    y = [den == 0 ? NaN : num/den for (num, den) in zip(t, d)]
    # The delta-method ratio error is unreliable at an unresolved denominator.
    # Keep the ratio itself. Report NaN only for its unresolved standard error.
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

const FIGURE5_STEM = "Figure5_operator_discrepancy"
const COMPARISON_PAIRS = ("MASH_PSBR", "MASH_SBR", "PSBR_SBR")

"""
Assemble the requested FC/radiation comparison records into NPZ and TSV plot data.
No dynamics, reconstruction or metric reevaluation occurs here. Returns the NPZ path.
"""
function prepare_figure5_plot(records_root, config_path, output_dir; stem = FIGURE5_STEM)
    config = read_json(config_path)
    payload = Dict{String,Any}()
    maximum_distance = 0.0
    mkpath(output_dir)
    tsv = IOBuffer()
    println(tsv, "case\ttime_fs\tMASH_B_N_radial_scale\t", join(COMPARISON_PAIRS, '\t'))
    for kind in ("fc", "rad")
        frames = Int.(config[kind]["frames"])
        records = [
            read_json(joinpath(records_root, kind, "frame_"*lpad(f, 3, '0')*".json")) for
            f in frames
        ]

        times = Float64[r["time_fs"] for r in records]
        curves = Dict(
            pair=>Float64[r["superfidelity_distances"][pair] for r in records] for
            pair in COMPARISON_PAIRS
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
                join((kind, times[i], scale[i], (curves[p][i] for p in COMPARISON_PAIRS)...), '\t'),
            )
        end
    end
    payload["y_limit"] = [max(1.02, 1.05maximum_distance)]
    target = joinpath(output_dir, stem*"_data.npz")
    npzwrite(target, payload)
    write(joinpath(output_dir, stem*"_data.tsv"), take!(tsv))
    target
end
