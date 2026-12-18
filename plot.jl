# Render saved figures with plot.jl [numbers] [--output RUN].
# Use --recompute-metric to recalculate Figure 10 distances from retained operators.
using MashBR: Readout, PaperWorkflow
using .Readout, LinearAlgebra, NPZ, TOML
const BASE = @__DIR__
const RUN = get(ENV, "MASH_BR_RUN_ROOT", BASE)

function plot_options(args)
    figures = Int[]
    output = scale = nothing
    recompute = false
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--output"
            isnothing(output) || error("Use --output only once")
            i += 1
            i <= length(args) && !startswith(args[i], "--") || error("--output needs a run folder")
            output = abspath(args[i])
        elseif arg == "--recompute-metric"
            recompute = true
        elseif arg in ("--paper-scales", "--auto-scales")
            mode = arg == "--paper-scales" ? "paper" : "auto"
            isnothing(scale) || scale == mode || error("Choose one colour-scale mode")
            scale = mode
        else
            n = tryparse(Int, arg)
            n !== nothing && 2 <= n <= 10 || error("Expected figure 2-10 or a recognised option, got $arg")
            push!(figures, n)
        end
        i += 1
    end
    isempty(figures) && (figures = recompute ? [10] : collect(2:10))
    (; figures, root = something(output, RUN), recompute, scale)
end

"""Re-evaluate Figure 10 from saved operators, without trajectories or reconstruction."""
function recompute_metric(root = RUN)
    BLAS.set_num_threads(Threads.nthreads())
    started = time()
    original = joinpath(root, "output/paper/derived/figure10_records")
    records = joinpath(root, "output/paper/derived/figure10_recomputed_metrics")
    raw = joinpath(root, "output/paper/raw")
    for kind in ("fc", "rad")
        # Read the optical-ground index from the saved radiative preparation.
        ground_index = if kind == "rad"
            contract = TOML.parsefile(joinpath(root, "output/mash", kind, "contract.toml"))
            contract["settings"]["radiation"]["ground_index"]
        else
            nothing
        end
        with_matrix_streams(Readout.quantum_files(raw, kind)...) do br, sbr
            # Both quantum operators must cover the same saved times for pairwise distances.
            br.times == sbr.times || error("$kind quantum operator schedules do not match")
            for (index, ((t, a), (st, b))) in enumerate(zip(br, sbr))
                # Compare FC or illuminated operators at exactly the same physical time.
                t==st || error("$kind quantum operator times do not match")
                kind == "rad" && t == 0 && continue
                ti = Int(t)
                stem = "frame_"*lpad(index-1, 3, '0')*".json"
                record = read_json(joinpath(original, kind, stem))
                mash =
                    npzread(joinpath(raw, kind*"_mash_operators", "rho_"*lpad(ti, 3, '0')*"fs.npy"))
                distances, audit = evaluate_superfidelity_metric(mash, a, b; ground_index)
                merge!(
                    record,
                    Dict(
                        "superfidelity_distances" => distances,
                        "superfidelity_metric" => audit,
                        "metric_recomputed_from_retained_operators" => true,
                    ),
                )
                write_json(joinpath(records, kind, stem), record)
            end
        end
    end
    metric_seconds = time() - started
    payload = prepare_figure10_plot(
        records,
        joinpath(root, "audit/figure10_config.json"),
        joinpath(root, "output/paper/figures"),
    )
    write_json(
        joinpath(root, "audit/metric_replot.json"),
        Dict(
            "recomputed_metric" => true,
            "metric_seconds" => metric_seconds,
            "total_wall_seconds" => time()-started,
        ),
    )
    payload
end

"""Render selected figure numbers from saved payloads, without numerical recalculation."""
function plot_figures(figures = 2:10; root = RUN)
    PaperWorkflow.preflight(figures)
    output = joinpath(root, "output/paper/figures")
    environment = Dict(
        "MPLCONFIGDIR" => joinpath(root, "runtime/matplotlib"),
        "FIGURE_OUTPUT_DIR" => output,
        "MASH_BR_RUN_ROOT" => root,
    )
    mkpath(environment["MPLCONFIGDIR"])
    for figure in figures
        if haskey(PaperWorkflow.WIGNER_VIEWS, figure)
            kind, view = PaperWorkflow.WIGNER_VIEWS[figure]
            # Rebuild a missing Wigner payload from the saved kernels.
            if !isfile(joinpath(output, "$(kind)_$view.npz"))
                Readout.prepare_wigner_plot(joinpath(root, "output"), kind, output; torsion = view == "torsion")
            end
        end
        println("Rendering Figure ", figure)
        command = PaperWorkflow.plot_command(figure, output)
        run(addenv(Cmd(command; dir = BASE), environment...))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    options = try
        plot_options(ARGS)
    catch err
        err isa InterruptException && rethrow()
        println(stderr, "Input error: ", sprint(showerror, err))
        exit(1)
    end
    isnothing(options.scale) || (ENV["MASH_BR_PLOT_SCALES"] = options.scale)
    options.recompute && recompute_metric(options.root)
    plot_figures(options.figures; root = options.root)
end
