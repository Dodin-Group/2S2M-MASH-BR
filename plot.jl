# Render saved figures with plot.jl [numbers] [--output RUN]. Only --recompute-metric evaluates Figure
# 8 distances again from retained operators.
using MashBR: Readout, PaperWorkflow
using .Readout, LinearAlgebra, NPZ, TOML
const BASE = @__DIR__
const PLOT_ARGS = copy(ARGS)
const RECOMPUTE = "--recompute-metric" in PLOT_ARGS
if abspath(PROGRAM_FILE) == (@__FILE__)
    # Validate figure numbers and rendering options before opening the requested run.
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
                n !== nothing && 2 <= n <= 8 ||
                    error("Expected figure 2-8 or a recognised option, got $arg")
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
        # Require an explicit path after --output so replotting reads the intended calculation.
        option<length(PLOT_ARGS) && !startswith(PLOT_ARGS[option+1], "--") ||
            error("--output needs a run folder")
        path=abspath(PLOT_ARGS[option+1])
        deleteat!(PLOT_ARGS, option:(option+1))
        path
    end
end

"""Re-evaluate Figure 8 from saved operators, without trajectories or reconstruction."""
function recompute_metric()
    BLAS.set_num_threads(Threads.nthreads())
    started = time()
    original = Readout.saved_input(joinpath(RUN, "output/paper/derived"), "figure8_records", "figure5_records")
    records = joinpath(RUN, "output/paper/derived/figure8_recomputed_metrics")
    raw = joinpath(RUN, "output/paper/raw")
    for kind in ("fc", "rad")
        # Read the optical-ground index from the saved radiative preparation.
        ground_index = if kind == "rad"
            contract = TOML.parsefile(joinpath(RUN, "output/mash", kind, "contract.toml"))
            contract["settings"]["radiation"]["ground_index"]
        else
            nothing
        end
        with_matrix_streams(
            Readout.quantum_input(raw, kind, "psbr"),
            joinpath(raw, kind*"_sbr.npz"),
        ) do ps, ss
            # Both quantum operators must cover the same saved times for pairwise distances.
            ps.times==ss.times || error("PSBR/SBR operator schedules do not match")
            for (index, ((t, a), (st, b))) in enumerate(zip(ps, ss))
                # Compare FC or illuminated operators at exactly the same physical time.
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
        Readout.saved_input(joinpath(RUN, "audit"), "figure8_config.json", "figure5_config.json"),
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
function plot_figures(figures = 2:8)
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
    metric = Readout.saved_input(output, "figure8_operator_discrepancy_data.npz", "Figure5_operator_discrepancy_data.npz")
    commands = Dict(
        4 => `$python plotters/wigner.py fc`,
        7 => `$python plotters/wigner.py rad`,
        2 => `$julia --project=$(joinpath(BASE,"plotters")) plotters/plot_figure2.jl`,
        3 => `$python plotters/plot_figure3.py`,
        5 => `$python plotters/plot_figure5.py`,
        6 => `$python plotters/plot_figure6.py`,
        8 => `$python plotters/plot_figure8.py --payload $metric --output-dir $output`,
    )
    for figure in figures
        if figure in (4,7)
            kind = figure == 4 ? "fc" : "rad"
            # Kernel-only archives predate the Julia plot payload. Rebuild it without propagation.
            if !isfile(joinpath(output,kind*"_wigner.npz"))
                Readout.prepare_wigner_plot(joinpath(RUN,"output"),kind,output)
            end
        end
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
    figures = isempty(numbers) ? (recompute ? [8] : 2:8) : parse.(Int, numbers)
    plot_figures(figures)
end
