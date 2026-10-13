# Replot saved payloads: julia --project=. plot.jl [figure numbers] [--output RUN].
# --recompute-metric recalculates Figure 5 from the retained full operators,
# without dynamics or inverse-Wigner reconstruction. Ordinary replotting does not.
using MashBR: Readout, PaperWorkflow
using .Readout, LinearAlgebra, NPZ, TOML
const BASE = @__DIR__
const PLOT_ARGS = copy(ARGS)
const RECOMPUTE = "--recompute-metric" in PLOT_ARGS
if abspath(PROGRAM_FILE) == (@__FILE__)
    # Validate user controls before reading operators or creating output folders.
    try
        index = 1
        while index <= length(PLOT_ARGS)
            arg = PLOT_ARGS[index]
            if arg == "--output"
                index += 1
                index <= length(PLOT_ARGS) && !startswith(PLOT_ARGS[index], "--") ||
                    error("--output needs a run folder")
            elseif arg in ("--recompute-metric", "--paper-scales", "--auto-scales")
                nothing
            else
                n = tryparse(Int, arg)
                n !== nothing && 1 <= n <= 5 ||
                    error("Expected figure 1-5 or a recognised option, got $arg")
            end
            index += 1
        end
        "--paper-scales" in PLOT_ARGS &&
            "--auto-scales" in PLOT_ARGS &&
            error("Choose one colour-scale mode")
        count(==("--output"), PLOT_ARGS) <= 1 || error("Use --output only once")
    catch err
        println(stderr, "Input error: ", sprint(showerror, err))
        exit(1)
    end
end
const RUN = let
    option=abspath(PROGRAM_FILE)==(@__FILE__) ? findfirst(==("--output"), PLOT_ARGS) : nothing
    if option===nothing
        get(ENV, "MASH_BR_RUN_ROOT", BASE)
    else
        # A missing folder argument must not silently replot a different run.
        option<length(PLOT_ARGS) && !startswith(PLOT_ARGS[option+1], "--") ||
            error("--output needs a run folder")
        path=abspath(PLOT_ARGS[option+1])
        deleteat!(PLOT_ARGS, option:(option+1))
        path
    end
end

"""Re-evaluate Figure 5 from saved operators, without trajectories or reconstruction."""
function recompute_metric()
    BLAS.set_num_threads(Threads.nthreads())
    started = time()
    original = joinpath(RUN, "output/paper/derived/figure5_records")
    records = joinpath(RUN, "output/paper/derived/figure5_recomputed_metrics")
    raw = joinpath(RUN, "output/paper/raw")
    for kind in ("fc", "rad")
        # Use the run's saved preparation, not settings edited since propagation.
        ground_index = if kind == "rad"
            contract = TOML.parsefile(joinpath(RUN, "output/mash", kind, "contract.toml"))
            contract["settings"]["radiation"]["ground_index"]
        else
            nothing
        end
        with_matrix_streams(
            joinpath(raw, kind*"_psbr.npz"),
            joinpath(raw, kind*"_sbr.npz"),
        ) do ps, ss
            # zip must not silently truncate a mismatched saved history.
            ps.times==ss.times || error("PSBR/SBR operator schedules do not match")
            for (index, ((t, a), (st, b))) in enumerate(zip(ps, ss))
                # A different timestamp would compare physically different states.
                t==st || error("PSBR/SBR operator times do not match")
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
    payload = prepare_figure5_plot(
        records,
        joinpath(RUN, "audit/figure5_config.json"),
        joinpath(RUN, "output/paper/figures"),
    )
    write_json(
        joinpath(RUN, "audit/metric_replot.json"),
        Dict(
            "recomputed_metric" => true,
            "metric_seconds" => metric_seconds,
            "total_wall_seconds" => time()-started,
        ),
    )
    payload
end

"""Render selected figure numbers from saved payloads, without numerical recalculation."""
function plot_figures(figures = 1:5)
    PaperWorkflow.preflight(figures)
    julia = Base.julia_cmd()
    python = get(ENV, "PYTHON_EXE", "python3")
    output = joinpath(RUN, "output/paper/figures")
    environment = Dict(
        "MPLCONFIGDIR" => joinpath(RUN, "runtime/matplotlib"),
        "FIGURE_OUTPUT_DIR" => output,
        "MASH_BR_RUN_ROOT" => RUN,
    )
    mkpath(environment["MPLCONFIGDIR"])
    commands = Dict(
        1 => `$julia --project=$(joinpath(BASE,"plotters")) plotters/plot_figure1.jl`,
        2 => `$python plotters/plot_figure2.py`,
        3 => `$python plotters/plot_figure3.py`,
        4 => `$python plotters/plot_figure4.py`,
        5 => `$python plotters/plot_figure5.py --payload $output/Figure5_operator_discrepancy_data.npz --output-dir $output`,
    )
    for figure in figures
        println("Rendering Figure ", figure)
        run(addenv(Cmd(commands[figure]; dir = BASE), environment...))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    "--auto-scales" in PLOT_ARGS && (ENV["MASH_BR_PLOT_SCALES"] = "auto")
    "--paper-scales" in PLOT_ARGS && (ENV["MASH_BR_PLOT_SCALES"] = "paper")
    filter!(x -> !(x in ("--paper-scales", "--auto-scales")), PLOT_ARGS)
    recompute = RECOMPUTE
    recompute && recompute_metric()
    numbers = filter(!=("--recompute-metric"), PLOT_ARGS)
    figures = isempty(numbers) ? (recompute ? [5] : 1:5) : parse.(Int, numbers)
    plot_figures(figures)
end
