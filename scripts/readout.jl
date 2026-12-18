using MashBR: Readout
using .Readout, LinearAlgebra, TOML, NPZ
const BASE=dirname(@__DIR__)
const RUN=get(ENV, "MASH_BR_RUN_ROOT", BASE)

"""
Read FC or radiative gain records alongside both quantum operators in time order.
Save each reconstructed MASH operator before normalisation and remove the
temporary records once the corresponding Figure 10 distances have been saved.
Only radiation's comparison copies exclude the optical-ground row and column.
"""
function process_case(kind)
    BLAS.set_num_threads(Threads.nthreads())
    contract=TOML.parsefile(joinpath(RUN, "output/mash", kind, "contract.toml"))
    ground_index=kind=="rad" ? contract["settings"]["radiation"]["ground_index"] : nothing
    result=TOML.parsefile(joinpath(RUN, "output/mash", kind, "result.toml"))
    paper=joinpath(RUN, "output/paper")
    basis=npzread(joinpath(paper, "basis/dynamics.npz"), ["vecs", "x", "phi"])
    reader=BinnedReadout(GridWigner(vec(basis["x"]), vec(basis["phi"])), basis["vecs"])
    temporary=joinpath(RUN, contract["temporary_path"])
    initial=read_array(joinpath(temporary,"launch.bin"),(8,contract["ntraj"]))
    control=Readout.launch_control(reader,initial,basis,contract["settings"],Symbol(kind))
    initial=nothing
    basis=nothing
    GC.gc()
    counts = Dict(zip(contract["operator_times_fs"], result["record_counts"]))
    destination=joinpath(RUN, "output/paper/derived/figure10_records", kind)
    matrices=joinpath(RUN, "output/paper/raw", kind*"_mash_operators")
    mkpath(destination)
    mkpath(matrices)
    with_matrix_streams(Readout.quantum_files(joinpath(paper, "raw"), kind)...) do br_stream, sbr_stream
        # Match the lengths of the two quantum histories before pairing their operators.
        br_stream.times==sbr_stream.times || error("$kind quantum operator schedules do not match")
        for (index, ((br_time_fs, br), (sbr_time_fs, sbr))) in
            enumerate(zip(br_stream, sbr_stream))
            # Check that both matrices refer to the same physical snapshot.
            br_time_fs == sbr_time_fs || error("$kind quantum operator times do not match")
            frame_time_fs=Int(br_time_fs)
            kind=="rad" && iszero(frame_time_fs) && continue
            started=time()
            frame_path=joinpath(temporary, "frame_$frame_time_fs.bin")
            mash=with_frame(frame_path, contract["ntraj"], counts[frame_time_fs]) do frame
                reconstruct_controlled!(reader,frame,control)
            end
            native_path=joinpath(matrices, "rho_"*lpad(frame_time_fs, 3, '0')*"fs.npy")
            npzwrite(native_path*".tmp", mash)
            mv(native_path*".tmp", native_path; force = true)
            # Save the MASH operator before the optical-ground projection for Figures 9 and 10(b).
            distances, metric=evaluate_superfidelity_metric(mash, br, sbr; ground_index)
            write_json(
                joinpath(destination, "frame_"*lpad(index-1, 3, '0')*".json"),
                Dict(
                    "case"=>kind,
                    "frame"=>index-1,
                    "time_fs"=>br_time_fs,
                    "superfidelity_distances"=>distances,
                    "superfidelity_metric"=>metric,
                ),
            )
            rm(frame_path)
            println(
                kind,
                " ",
                frame_time_fs,
                " fs: ",
                distances,
                "; ",
                round(time()-started; digits = 2),
                " s",
            )
            flush(stdout)
        end
    end
    rm(joinpath(temporary, "trace_weights.bin"))
    rm(joinpath(temporary,"launch.bin"))
    rm(temporary)
end


"""Read native Float64 bytes and reshape using the producer's recorded dimensions."""
function read_array(path, shape)
    reshape(reinterpret(Float64, read(path)), Tuple(Int.(shape)))
end

"""
Combine MASH and quantum results for the FC densities (Figure 3) or radiative response (Figure 7).
Writes a renderer-ready NPZ plus preparation metadata and returns the NPZ path.
All three methods must have the requested snapshots.
"""
function prepare_mannouch_density(kind, output)
    path=joinpath(RUN, "output/mash", kind)
    contract=TOML.parsefile(joinpath(path, "contract.toml"))
    result=TOML.parsefile(joinpath(path, "result.toml"))

    settings=contract["settings"]
    grid=settings["grid"]
    x=collect(range(grid["x_lo"], grid["x_hi"]; length = grid["nx"]))
    phi=grid["phi_lo"] .+ (0:(grid["nphi"]-1))*2pi/grid["nphi"]
    snapshots=settings["figures"][kind*"_snapshots_fs"]
    snapshot_indices=[something(findfirst(==(t), contract["snapshot_times_fs"])) for t in snapshots]
    density=read_array(joinpath(path, "density.bin"), result["density_shape"])
    se=read_array(joinpath(path, "density_se.bin"), result["density_shape"])
    yield_stats=yield_statistics(
        read_array(joinpath(path, "stats.bin"), result["stats_shape"]),
        contract["ntraj"],
    )
    payload=Dict{String,Any}(
        "x"=>x,
        "phi"=>phi,
        "phi_deg"=>rad2deg.(phi),
        "snapshots_fs"=>snapshots,
        "mash_density"=>permutedims(density[1:2, :, :, snapshot_indices], (4, 1, 2, 3)),
        "mash_density_se"=>permutedims(se[1:2, :, :, snapshot_indices], (4, 1, 2, 3)),
        "mash_times_fs"=>contract["times_fs"],
        "mash_yield"=>yield_stats.y,
        "mash_yield_se"=>yield_stats.se,
        "mash_yield_lower"=>yield_stats.y-1.96yield_stats.se,
        "mash_yield_upper"=>yield_stats.y+1.96yield_stats.se,
        "end_time_fs"=>[Float64(contract["end_fs"])],
    )
    raw=joinpath(RUN, "output/paper/raw")
    for method in Readout.quantum_methods(kind)
        quantum_data=npzread(
            joinpath(raw, "$(kind)_$(method).npz"),
            [
                "time_step_fs",
                "times_fs",
                "x_grid",
                "phi_grid",
                "quantum_yield",
                kind=="fc" ? "rho_2d" : "rho_2d_radiative_response",
            ],
        )

        times=vec(quantum_data["times_fs"])
        rho=quantum_data[kind=="fc" ? "rho_2d" : "rho_2d_radiative_response"]
        # Read the requested quantum and MASH times exactly; interpolation would compare different
        # propagation histories.
        all(t -> t in times, snapshots) ||
            error("Quantum output lacks a requested snapshot. Rerun the quantum stage.")
        selected=cat([rho[:, :, :, findfirst(==(t), times)] for t in snapshots]...; dims = 4)
        payload[method*"_density"]=permutedims(selected, (4, 1, 2, 3))
        payload[method*"_times_fs"]=times
        payload[method*"_yield"]=vec(quantum_data["quantum_yield"])
    end
    stem=kind=="fc" ? "figure3_fc_dynamics" : "figure7_radiation"
    mkpath(output)
    destination=joinpath(output, stem*".npz")
    npzwrite(destination, payload)
    write_json(
        joinpath(output, stem*".json"),
        Dict(
            "case"=>kind,
            "ntraj"=>contract["ntraj"],
            "dt_fs"=>contract["dt_fs"],
            "numerical_implementation"=>"Julia",
            "raw_estimator"=>true,
            "FC_95_percent_yield_band"=>kind=="fc",
            "radiation_significance_mask"=>false,
            "quantum_snapshot_readout"=>"Exact requested integration steps",
        ),
    )
    destination
end

"""Export six compact endpoint NPZs for SI Figure S4 from a completed 3 ps run of Figures 3 and 7.

Only the final coordinate fields are copied. No propagation, smoothing or
normalisation is performed. Radiation retains the signed gain-minus-loss response.
"""
function export_endpoints(output; expected_time_fs = 3000.0)
    mkpath(output)
    for kind in ("fc", "rad")
        path = joinpath(RUN, "output/mash", kind)
        contract = TOML.parsefile(joinpath(path, "contract.toml"))
        result = TOML.parsefile(joinpath(path, "result.toml"))
        # Require the actual 3000 fs endpoint for the long-time SI figure.
        contract["end_fs"] == expected_time_fs ||
            error("$kind MASH endpoint is not $expected_time_fs fs")
        g = contract["settings"]["grid"]
        key = kind == "fc" ? "rho_2d" : "rho_2d_radiative_response"
        density = read_array(joinpath(path, "density.bin"), result["density_shape"])
        i = findfirst(==(expected_time_fs), contract["snapshot_times_fs"])
        payload = Dict(
            "x_grid"=>collect(range(g["x_lo"], g["x_hi"]; length = g["nx"])),
            "phi_grid"=>g["phi_lo"] .+ (0:(g["nphi"]-1)) .* (2pi/g["nphi"]),
            "times_fs"=>[Float64(expected_time_fs)],
            key=>density[1:2, :, :, i:i],
        )
        for method in ("mash", Readout.quantum_methods(kind)...)
            if method != "mash"
                raw = npzread(
                    joinpath(RUN, "output/paper/raw/$(kind)_$(method).npz"),
                    ["times_fs", "x_grid", "phi_grid", key],
                )
                last(raw["times_fs"]) == expected_time_fs ||
                    error("$kind $method endpoint is not $expected_time_fs fs")
                payload = Dict(
                    "times_fs"=>[Float64(expected_time_fs)],
                    "x_grid"=>raw["x_grid"],
                    "phi_grid"=>raw["phi_grid"],
                    key=>raw[key][:, :, :, end:end],
                )
            end
            destination = joinpath(output, "$(kind)_$(method).npz")
            npzwrite(destination*".tmp.npz", payload)
            mv(destination*".tmp.npz", destination; force = true)
        end
    end
    output
end

function main()
    BLAS.set_num_threads(Threads.nthreads())
    kind=ARGS[1]
    out=length(ARGS)>1 ? abspath(ARGS[2]) : joinpath(RUN, "output/paper/figures")
    fixed=joinpath(BASE, "readout/data/figure6_reference.npz")
    if kind in ("reconstruct-fc", "reconstruct-rad")
        process_case(split(kind, '-')[2])
    elseif kind in ("wigner-fc", "wigner-rad", "torsion-fc", "torsion-rad")
        println(Readout.prepare_wigner_plot(joinpath(RUN,"output"), split(kind,'-')[2], out; torsion=startswith(kind,"torsion")))
    elseif kind in ("fc", "rad")
        println(prepare_mannouch_density(kind, out))
    elseif kind == "operator-action"
        println(prepare_figure6_plot(fixed, joinpath(out, "figure6_plot_data.npz")))
    elseif kind == "operator-distances"
        println(
            prepare_figure10_plot(
                joinpath(RUN, "output/paper/derived/figure10_records"),
                joinpath(RUN, "audit/figure10_config.json"),
                out,
            ),
        )
    elseif kind=="endpoints"
        println(export_endpoints(out))
    else
        error("Unknown readout stage: $kind")
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
