module PaperWorkflow
using Dates, JSON3, SHA, TOML
using ..Settings
using ..Readout: FIGURE8_STEM, WIGNER_VIEWS
using LinearAlgebra, InteractiveUtils
export main, make_plan, parse_options
const BASE = @__DIR__
const MAIN = ["fig$i" for i in 1:8]
const SUPPLEMENT = ["s$i" for i in 1:7]
const DEFAULT_FIGURES = filter(!=("fig2"), MAIN)  # Figure 2 is a schematic.
const SNAPSHOTS = Dict("fc"=>("fig3","fig4","fig5","s5"), "rad"=>("fig6","fig7","s6","s7"))

function figure_id(arg)
    name = lowercase(strip(string(arg)))
    id = startswith(name, "s") || startswith(name, "fig") ? name : "fig"*name
    id in MAIN || id in SUPPLEMENT || error("Expected a figure from 1–8 or S1–S7, got $arg")
    String(id)
end

struct Stage
    name::String
    command::Cmd
    products::Vector{String}
    signature::String
    operators::Bool
end

struct Plan
    settings::Dict{String,Any}
    figures::Vector{String}
    root::String
    operators::Bool
    fresh::Bool
    stages::Vector{Stage}
    signatures::Dict{String,String}
    sources::Dict{String,String}
    plot_sources::Dict{String,String}
end

digest(x) = bytes2hex(sha256(sprint(io -> TOML.print(io, x; sorted = true))))
data(p, path) = joinpath(p.root, "output", path)
audit(p, path) = joinpath(p.root, "audit", path)
julia(p, script, args...) =
    `$(Base.julia_cmd()) --project=$BASE --threads=$(p.settings["run"]["threads"]) $script $args`
python(script, args...) = `$(get(ENV,"PYTHON_EXE","python3")) $script $args`

source_hash(path) = bytes2hex(sha256(read(joinpath(BASE, path))))

# Hash shared files once per plan. Rendering also depends on the plotting code.
function source_hashes()
    paths = ["Project.toml", "Manifest.toml", "requirements.txt",
             "plotters/Project.toml", "plotters/Manifest.toml"]
    append!(paths, filter(f -> endswith(f, ".jl"), readdir(BASE)))
    for folder in ("src", "quantum", "mash", "readout", "scripts", "supplement")
        for (root, _, files) in walkdir(joinpath(BASE, folder)), file in files
            endswith(file, ".jl") && push!(paths, relpath(joinpath(root, file), BASE))
        end
    end
    sources = Dict(path => source_hash(path) for path in paths)
    plots = copy(sources)
    for dir in ("plotters","supplement"), file in readdir(joinpath(BASE,dir))
        if splitext(file)[2] in (".py",".jl",".tex",".csv")
            path = joinpath(dir, file)
            plots[path] = source_hash(path)
        end
    end
    return sources, plots
end

paper_settings() = load_settings(joinpath(BASE, "settings.toml"))

function is_paper_settings(settings, reference = paper_settings())
    candidate = deepcopy(settings)
    # Trajectory seeds are independent of the number of workers.
    candidate["run"]["threads"] = reference["run"]["threads"]
    for kind in ("fc", "rad")
        key = kind * "_snapshots_fs"
        isempty(candidate["figures"][key]) &&
            (candidate["figures"][key] = reference["figures"][key])
    end
    digest(candidate) == digest(reference)
end

"""Register a stage once, keyed by its scientific inputs, source and upstream stages."""
function stage!(
    p,
    name,
    command,
    products;
    dependencies = String[],
    settings = Dict(),
    rendering = false,
    operators = false,
)
    haskey(p.signatures, name) && return
    sources = rendering ? p.plot_sources : p.sources
    signature = digest(
        Dict(
            "settings" => settings,
            "sources" => sources,
            "dependencies" => Dict(key => p.signatures[key] for key in dependencies),
        ),
    )
    push!(p.stages, Stage(name, command, products, signature, operators))
    p.signatures[name] = signature
end

function need_structure!(p)
    s=p.settings
    stage!(
        p,
        "structure",
        julia(p, "scripts/run_quantum.jl", "structure"),
        [data(p, "paper/basis/structure.npz")];
        settings = Dict(
            "model"=>s["model"],
            "grid"=>s["grid"],
            "states"=>s["basis"]["structural_states"],
        ),
    )
end

"""Build the dynamics basis once, reusing Figure 1's larger solve when requested."""
function need_dynamics_basis!(p)
    s=p.settings
    from_structure="fig1" in p.figures
    from_structure && need_structure!(p)
    mode=from_structure ? "dynamics-from-structure" : "dynamics"
    # Direct and structural-basis routes select the same positive-parity subspace to eigensolver
    # precision. Reuse a valid dynamics basis from either route.
    stage!(
        p,
        "dynamics",
        julia(p, "scripts/run_quantum.jl", mode),
        [data(p, "paper/basis/dynamics.npz")];
        settings = Dict(
            "model"=>s["model"],
            "grid"=>s["grid"],
            "states"=>s["basis"]["expected_states"],
            "cutoff_ev"=>s["basis"]["energy_cutoff_ev"],
        ),
    )
end

"""Construct phonon factors in the already registered dynamics basis."""
function need_phonon_factors!(p)
    stage!(
        p,
        "factors",
        julia(p, "scripts/run_quantum.jl", "factors"),
        [data(p, "paper/factors/phonon_br.npz")];
        dependencies = ["dynamics"],
        settings = p.settings["phonon"],
    )
end

function case_times(p, kind)
    d=p.settings["dynamics"]
    saved_times(d[kind*"_end_fs"], d["frame_spacing_fs"])
end

function operator_products(p, kind)
    paths=String[]
    for (i, t) in enumerate(case_times(p, kind))
        kind=="rad" && t==0 && continue
        push!(paths, data(p, "paper/derived/figure8_records/$kind/frame_$(lpad(i-1,3,'0')).json"))
        push!(paths, data(p, "paper/raw/$(kind)_mash_operators/rho_$(lpad(Int(t),3,'0'))fs.npy"))
    end
    paths
end

function requested_views(p, kind)
    [string(WIGNER_VIEWS[id][2]) for id in p.figures
     if haskey(WIGNER_VIEWS, id) && first(WIGNER_VIEWS[id]) == kind]
end

function case_settings(p, kind)
    s=p.settings
    d=s["dynamics"]
    numerical=Dict(
        "time_step_fs"=>d["time_step_fs"],
        "wigner"=>requested_views(p, kind),
        "times"=>case_times(p, kind),
        "snapshots"=>s["figures"][kind*"_snapshots_fs"],
    )
    kind=="rad" && (numerical["radiation"]=s["radiation"])
    numerical
end

"""Propagate BR and SBR for FC, or PSBR and SBR under irradiation. Archive operators only for Figure 8."""
function need_quantum!(p, kind)
    stage!(
        p,
        kind*"_quantum",
        julia(p, "scripts/run_quantum.jl", kind),
        [data(p, "paper/raw/$(kind)_$(m).npz") for m in ("sbr", kind == "fc" ? "br" : "psbr")];
        dependencies = ["factors"],
        settings = case_settings(p, kind),
        operators = p.operators,
    )
end

"""Collect MASH coordinates, yields and direct bins without a vibronic basis."""
function need_mash!(p, kind)
    s=p.settings
    wigner=!isempty(requested_views(p, kind))
    products=[data(p, "mash/$kind/$f") for f in ("contract.toml", "result.toml", "density.bin", "density_se.bin", "stats.bin")]
    wigner && push!(products, data(p, "mash/$kind/wigner.npz"))
    stage!(
        p,
        kind*"_mash",
        julia(p, "scripts/mash_collect.jl", kind, s["run"]["trajectories"]),
        products;
        settings = Dict(
            "model"=>s["model"],
            "phonon"=>s["phonon"],
            "radiation"=>kind=="rad" ? s["radiation"] : Dict(),
            "grid"=>s["grid"],
            "schedule"=>case_settings(p, kind),
            "trajectories"=>s["run"]["trajectories"],
        ),
        operators = p.operators,
    )
end

"""Compare the MASH operator with both quantum operators and remove the temporary records."""
function need_operators!(p, kind)
    stage!(
        p,
        kind*"_readout",
        julia(p, "scripts/readout.jl", "reconstruct-"*kind),
        operator_products(p, kind);
        dependencies = ["dynamics", kind*"_quantum", kind*"_mash"],
    )
end

function need_preparation!(p, kind)
    haskey(p.signatures, kind * "_mash") && return
    need_dynamics_basis!(p)
    need_phonon_factors!(p)
    need_quantum!(p, kind)
    need_mash!(p, kind)
    # Finish one preparation before storing trajectory records for the next.
    p.operators && need_operators!(p, kind)
end

"""Use the same renderer for a new calculation and for plot.jl."""
function plot_command(id; threads = nothing)
    if id == "fig1"
        project = joinpath(BASE, "plotters")
        options = isnothing(threads) ? String[] : ["--threads=$threads"]
        return `$(Base.julia_cmd()) --project=$project $options plotters/plot_figure1.jl`
    elseif haskey(WIGNER_VIEWS,id)
        return python("plotters/wigner.py", replace(id,"fig"=>""))
    elseif id == "s4"
        return python("plotters/plot_s4.py")
    elseif id in SUPPLEMENT
        return python("supplement/plot_$id.py")
    end
    python("plotters/plot_figure$(last(id)).py")
end

function figure_data!(p, id, cmd, products, dependencies; settings=Dict())
    name = id*"_data"
    stage!(p, name, cmd, products; dependencies, settings)
    [name]
end

"""Declare numerical dependencies once, even when multiple views share a trajectory."""
function inputs!(p, id)
    if id == "fig1"
        need_structure!(p)
        return figure_data!(p,id,julia(p,"scripts/run_quantum.jl","eigenstructure"),
                            [data(p,"paper/derived/figure1_plot_data.npz")], ["structure"])
    elseif id == "fig2"
        return String[]  # TikZ schematic
    elseif id in ("s1","s2","s3")
        return figure_data!(p,id,julia(p,"supplement/$id.jl"),
                            [data(p,"paper/derived/$id.npz")],String[]; settings=p.settings)
    elseif id in ("fig8","s4")
        for kind in ("fc","rad")
            need_preparation!(p,kind)
        end
        if id == "s4"
            names = ("fc_mash","fc_br","fc_sbr","rad_mash","rad_psbr","rad_sbr")
            out = data(p, "endpoints")
            return figure_data!(p,id,julia(p,"scripts/readout.jl","endpoints",out),
                                [joinpath(out,"$name.npz") for name in names],
                                ["fc_quantum","fc_mash","rad_quantum","rad_mash"])
        end
        return figure_data!(p,id,julia(p,"scripts/readout.jl","operator-distances"),
                            [data(p,"paper/figures/$(FIGURE8_STEM)_data.$ext") for ext in ("npz","tsv")],
                            ["fc_readout","rad_readout"])
    end
    kind = id in SNAPSHOTS["fc"] ? "fc" : "rad"
    need_preparation!(p, kind)
    if haskey(WIGNER_VIEWS,id)
        readout, stem = id, id
    else
        readout = kind
        stem = kind=="fc" ? "figure3_fc_dynamics" : "figure6_radiation"
    end
    figure_data!(p,id,julia(p,"scripts/readout.jl",readout),[data(p,"paper/figures/$stem.npz")],
                 [kind*"_quantum",kind*"_mash"])
end

function make_plan(settings, figures, root; fresh = false)
    ids = sort!(unique(figure_id.(figures)))
    p = Plan(settings, ids, abspath(root), "fig8" in ids, fresh,
             Stage[], Dict(), source_hashes()...)
    output = data(p,"paper/figures")
    for id in ids
        dependencies = inputs!(p,id)
        stage!(p, "render_$id", plot_command(id; threads=settings["run"]["threads"]),
               [joinpath(output,"$id.$ext") for ext in ("pdf","png")]; dependencies, rendering=true)
    end
    p
end

receipt(p, s) = audit(p, "stages/"*s.name*".toml")
function reusable(p, s)
    p.fresh && return false
    path=receipt(p, s)
    isfile(path) || return false
    r=TOML.parsefile(path)
    get(r, "signature", "")==s.signature || return false
    s.operators && !get(r, "operators", false) && return false
    all(isfile, s.products) || return false
    if endswith(s.name, "_mash") && p.operators
        kind=first(split(s.name, '_'))
        reconstruction=only(filter(x->x.name==kind*"_readout", p.stages))
        # Reconstruction consumes temporary phase-space records. If the saved operators are
        # incomplete, check that the records still exist before reusing the collection.
        if !reusable(p, reconstruction)
            times=case_times(p, kind)
            kind=="rad" && (times=times[2:end])
            all(t->isfile(data(p, "temporary/$kind/frame_$(Int(t)).bin")), times) || return false
            isfile(data(p, "temporary/$kind/trace_weights.bin")) || return false
        end
    end
    true
end

"""Conservative peak additional storage, consuming one preparation's records at a time."""
function storage_estimate(p)
    pending = filter(s -> !reusable(p, s), p.stages)
    isempty(pending) && return 0.0
    n=p.settings["basis"]["expected_states"]
    nt=p.settings["run"]["trajectories"]
    persistent=0.0
    peak=0.0
    for s in pending
        if endswith(s.name, "_quantum")
            kind=first(split(s.name, '_'))
            f=length(case_times(p, kind))
            bytes=p.operators ? 16.0n^2*f : 0.0
            # Estimate storage for both quantum methods, including signed and excitation-conditioned
            # coordinate outputs under radiation.
            fields=kind=="fc" ? 2 : 6
            populations=kind=="fc" ? 2 : 4
            g=p.settings["grid"]
            persistent+=2bytes+8.0f*(2*g["nx"]*g["nphi"]*fields+n*populations)
            peak=max(peak, persistent+bytes)
        elseif endswith(s.name, "_mash") && p.operators
            f=length(case_times(p, first(split(s.name, '_'))))
            peak=max(peak, persistent+32.0nt*f+8nt+16.0n^2*f)
        elseif endswith(s.name, "_readout")
            persistent+=16.0n^2*length(case_times(p, first(split(s.name, '_'))))
        end
    end
    max(peak, persistent)+2.0^30
end

function write_comparison(p)
    comparison=Dict(
        kind=>Dict(
            "frames"=>collect((kind=="fc" ? 0 : 1):(length(case_times(p, kind))-1)),
            "end_time_fs"=>last(case_times(p, kind)),
        ) for kind in ("fc", "rad")
    )
    open(io->JSON3.pretty(io, comparison), audit(p, "figure8_config.json"), "w")
end

function execute(p; dry = false)
    println("Figures: ", join(p.figures, ", "), "; run folder: ", p.root)
    if dry
        for s in p.stages
            println(reusable(p, s) ? "  reuse  " : "  run    ", s.name)
        end
        needed=storage_estimate(p)
        println(
            "Conservative additional-disk estimate: ",
            round(needed/2.0^30; digits = 1),
            " GiB (informational; not enforced)",
        )
        return p
    end
    preflight(p.figures)
    mkpath(audit(p, "stages"))
    lock=audit(p, "run.lock")
    # Only one calculation may write operators into a given run directory at once.
    isdir(lock) &&
        error("Run folder is locked: $lock. Check the existing run before removing a stale lock.")
    mkdir(lock)
    try
        settings_path=audit(p, "settings.toml")
        open(io->TOML.print(io, p.settings; sorted = true), settings_path, "w")
        write_environment(p)
        p.operators && write_comparison(p)
        mkpath(audit(p, "logs"))
        mkpath(joinpath(p.root, "runtime/matplotlib"))
        environment=Dict(
            "MASH_BR_SETTINGS"=>settings_path,
            "MASH_BR_RUN_ROOT"=>p.root,
            "MASH_BR_WIGNER_FC"=>join(requested_views(p,"fc"), ","),
            "MASH_BR_WIGNER_RAD"=>join(requested_views(p,"rad"), ","),
            "MASH_BR_OPERATORS"=>p.operators ? "1" : "0",
            "JULIA_NUM_THREADS"=>string(p.settings["run"]["threads"]),
            "OPENBLAS_NUM_THREADS"=>string(p.settings["run"]["threads"]),
            "OMP_NUM_THREADS"=>string(p.settings["run"]["threads"]),
            "MPLCONFIGDIR"=>joinpath(p.root, "runtime/matplotlib"),
            "FIGURE_OUTPUT_DIR"=>data(p, "paper/figures"),
        )
        timings=Dict{String,Float64}()
        stamp=Dates.format(now(UTC), "yyyymmddTHHMMSSsss")
        for s in p.stages
            reusable(p, s) && continue
            # Clear the previous completion receipt before replacing a stage's output.
            rm(receipt(p, s); force = true)
            println("=== ", s.name, " ===")
            flush(stdout)
            start=time()
            logpath=audit(p, "logs/"*s.name*".log")
            open(logpath, "w") do log
                command=ignorestatus(addenv(Cmd(s.command; dir = BASE), environment...))
                process=run(pipeline(command; stdout = log, stderr = log))
                # Mark a stage complete only after its command succeeds and its products exist.
                success(process) || error("Stage $(s.name) failed. Details: $logpath")
            end
            all(isfile, s.products) || error("Stage $(s.name) did not produce all declared outputs")
            timings[s.name]=time()-start
            open(
                io->TOML.print(io, Dict("signature"=>s.signature, "operators"=>s.operators)),
                receipt(p, s),
                "w",
            )
            for path in (audit(p, "timings.json"), audit(p, "timings_$stamp.json"))
                open(io->JSON3.pretty(io, timings), path, "w")
            end
            println(s.name, ": ", round(timings[s.name]; digits = 1), " s")
            flush(stdout)
        end
        println(
            "COMPLETE: ",
            round(sum(values(timings); init = 0.0)/60; digits = 2),
            " minutes; ",
            data(p, "paper/figures"),
        )
    finally
        rm(lock)
    end
    p
end

const HELP = """
Paper defaults: julia --project=. run.jl  (numerical Figures 1 and 3–8)
Custom figure:  julia --project=. run.jl --figure 3 --snapshots 0,50,200,500 --end-fs 2000
Operator distances: --figure 8 --end-fs 1000
Schematic: --figure 2
Supplement: --figures S1,S2,S3,S5,S6,S7 --output runs/si
3 ps endpoints: --figure S4 --output runs/s4

--figure N / --figures 1,3,7   Run the required stages for the selected figures
--end-fs T                    Final time in fs for the selected preparations
--fc-end-fs T --rad-end-fs T   Separate FC and radiation end times
--snapshots a,b,c,d           Four times for a single snapshot figure
--fc-snapshots a,b,c,d --rad-snapshots a,b,c,d
--trajectories N --threads N  Defaults: 10000000 and auto (min(8, Sys.CPU_THREADS))
--frame-spacing-fs T          Time between saved operators in fs (default 2)
--output PATH                Run folder containing output/, audit/ and runtime/
--config PATH                Settings TOML, default settings.toml
--fresh                      Recompute required stages instead of reusing matching outputs
--dry-run                    Print the plan and disk estimate without writing files
--help                       Show this text

Custom settings use an isolated runs/custom_<id>/ folder by default. Paper
defaults use the package folder. Only completed stages with matching receipts are reused.
"""

function parse_options(args; default_figures = DEFAULT_FIGURES)
    options=Dict{String,String}()
    flags=Set{String}()
    i=1
    values=Set([
        "figure",
        "figures",
        "end-fs",
        "fc-end-fs",
        "rad-end-fs",
        "snapshots",
        "fc-snapshots",
        "rad-snapshots",
        "trajectories",
        "threads",
        "frame-spacing-fs",
        "output",
        "config",
    ])
    while i<=length(args)
        key=args[i]
        startswith(key, "--") || error("Expected an option, got $key; see --help")
        key=key[3:end]
        if key in ("help", "fresh", "dry-run")
            push!(flags, key)
        else
            key in values || error("Unknown option --$key")
            i+=1
            i<=length(args) || error("Missing value for --$key")
            # Reject a missing argument before interpreting the next option as a run directory.
            startswith(args[i], "--") && error("Missing value for --$key")
            haskey(options, key) && error("Repeated option --$key")
            options[key]=args[i]
        end
        i+=1
    end
    "help" in flags && return nothing
    # Reject contradictory figure selections before launching trajectories.
    haskey(options, "figure") &&
        haskey(options, "figures") &&
        error("Use --figure or --figures, not both")
    figures = if haskey(options, "figure")
        [figure_id(options["figure"])]
    elseif haskey(options,"figures")
        figure_id.(split(options["figures"], ','))
    else
        figure_id.(default_figures)
    end
    unique!(figures)
    long_run = "s4" in figures
    long_run && length(figures) != 1 && error("Run S4 separately at its 3 ps horizon")
    s=load_settings(get(options, "config", joinpath(BASE, "settings.toml")))
    fc=any(in(figures), SNAPSHOTS["fc"]) || "fig8" in figures
    rad=any(in(figures), SNAPSHOTS["rad"]) || "fig8" in figures
    d=s["dynamics"]
    if long_run
        d["fc_end_fs"] = d["rad_end_fs"] = d["frame_spacing_fs"] = 3000.0
    end
    f=s["figures"]
    for key in ("trajectories", "threads")
        haskey(options, key) && (s["run"][key]=parse(Int, options[key]))
    end
    for (kind, field, active) in (("fc", "fc_end_fs", fc), ("rad", "rad_end_fs", rad))
        key=kind*"-end-fs"
        haskey(options, key) && !active && error("--$key has no requested dynamics branch")
        active &&
            (d[field]=parse(Float64, get(options, key, get(options, "end-fs", string(d[field])))))
    end
    haskey(options, "end-fs") && !(fc||rad) && error("This figure has no propagation horizon")
    if haskey(options, "snapshots")
        length(figures)==1 && only(figures) in (SNAPSHOTS["fc"]..., SNAPSHOTS["rad"]...) ||
            error("--snapshots requires one snapshot figure")
        key=only(figures) in SNAPSHOTS["fc"] ? "fc-snapshots" : "rad-snapshots"
        haskey(options, key) && error("Use only one snapshot option for this figure")
        options[key]=options["snapshots"]
    end
    for (kind,numbers) in SNAPSHOTS
        field=kind*"_end_fs"
        plotted=any(in(figures), numbers)
        key=kind*"-snapshots"
        haskey(options, key) && !plotted && error("--$key requires one of Figures $numbers")
        if haskey(options, key)
            f[kind*"_snapshots_fs"]=parse.(Float64, split(options[key], ','))
        elseif plotted && maximum(f[kind*"_snapshots_fs"])>d[field]
            error("The horizon is shorter than the default snapshots; supply four --$key values")
        end
        !plotted && (f[kind*"_snapshots_fs"]=Float64[])
    end
    haskey(options, "frame-spacing-fs") &&
        (d["frame_spacing_fs"]=parse(Float64, options["frame-spacing-fs"]))
    # Optical source bins and snapshot filenames both use the paper's integer-femtosecond time grid.
    d["time_step_fs"]==1 || error("This workflow uses the paper's 1 fs production step")
    for key in ("fc_end_fs", "rad_end_fs", "frame_spacing_fs")
        v=d[key]
        isfinite(v) && v>=1 && isinteger(v) || error("$key must be a positive integer number of fs")
    end
    for (kind, field) in (("fc", "fc_end_fs"), ("rad", "rad_end_fs"))
        ts=f[kind*"_snapshots_fs"]
        isempty(ts) && continue
        length(ts)==4 &&
        issorted(ts) &&
        length(unique(ts))==4 &&
        all(t->isfinite(t)&&isinteger(t)&&0<=t<=d[field], ts) ||
            error("$kind needs four increasing, distinct integer-fs snapshots within its horizon")
    end
    n=s["run"]["trajectories"]
    # Two full batches are needed for a trajectory sampling uncertainty.
    n>=4000 && n%2000==0 || error("Trajectory count must be a multiple of 2000, at least 4000")
    # Propagation requires at least one Julia worker thread.
    s["run"]["threads"]>=1 || error("Thread count must be positive")
    # The paper uses a 28 by 210 DVR for the reconstruction and coordinate readout.
    (s["grid"]["nx"], s["grid"]["nphi"])==(28, 210) ||
        error("The paper readout requires the 28 x 210 grid")
    "s5" in figures && last(f["fc_snapshots_fs"]) >= d["fc_end_fs"] &&
        error("S5 appends the FC endpoint. Choose four earlier FC snapshots.")
    any(in(figures), ("s6","s7")) && first(f["rad_snapshots_fs"]) == 0 &&
        error("S6 and S7 prepend zero. Choose four positive radiation snapshots.")
    config_from_dict(s)
    custom = !is_paper_settings(s)
    identity=digest(Dict("settings"=>s, "figures"=>figures))[1:12]
    root = get(options, "output", custom ? joinpath(BASE, "runs", "custom_"*identity) : BASE)
    isempty(strip(root)) && error("Specify a nonempty output directory")
    (
        settings = s,
        figures = figures,
        root = root,
        fresh = "fresh" in flags,
        dry = "dry-run" in flags,
    )
end

function main(args = ARGS; default_figures = DEFAULT_FIGURES)
    options=try
        parse_options(args; default_figures = default_figures)
    catch err
        err isa InterruptException && rethrow()
        println(stderr, "Input error: ", sprint(showerror, err), "\nSee --help.")
        return 1
    end
    options===nothing && return println(HELP)
    p=make_plan(options.settings, options.figures, options.root; fresh = options.fresh)
    execute(p; dry = options.dry)
    return 0
end

"""Check renderer dependencies before numerical work, without installing software."""
function preflight(figures)
    if any(id -> id != "fig1" && id != "fig2", figures)
        check = "import sys; sys.path.insert(0, sys.argv[1]); import matplotlib, numpy, scipy; from display import require_latex; require_latex()"
        cmd = python("-c", check, joinpath(BASE, "plotters"))
        success(pipeline(ignorestatus(Cmd(cmd; dir = BASE)); stdout = devnull)) || error(
            "Plotting setup is incomplete. Install requirements.txt and LaTeX with dvipng before running.",
        )
    end
    if any(in(figures), keys(WIGNER_VIEWS))
        Sys.which("pdftoppm") === nothing && error("Install Poppler (pdftoppm) for the manuscript PNGs")
        Sys.which("pdftex") === nothing && error("Install TeX (pdftex) for the selected figures")
    end
    if "fig2" in figures
        Sys.which("pdflatex") === nothing && error("Install pdfLaTeX with TikZ for Figure 2")
        Sys.which("pdftoppm") === nothing && error("Install Poppler for the Figure 2 PNG")
    end
    if "fig1" in figures
        env = joinpath(BASE, "plotters")
        cmd = `$(Base.julia_cmd()) --project=$env -e 'using CairoMakie, LaTeXStrings, NPZ'`
        success(pipeline(ignorestatus(cmd); stdout = devnull)) || error(
            "Install the Figure 1 environment with julia --project=plotters -e 'using Pkg; Pkg.instantiate()'",
        )
    end
end

function command_info(command)
    try
        read(pipeline(Cmd(command; dir = BASE); stderr = devnull), String)
    catch
        "unavailable"
    end
end

"""Record software and hardware needed to interpret timings and roundoff differences."""
function write_environment(p)
    info = Dict(
        "julia"=>sprint(versioninfo),
        "blas"=>string(BLAS.get_config()),
        "cpu"=>Sys.CPU_NAME,
        "cpu_threads"=>Sys.CPU_THREADS,
        "memory_bytes"=>Sys.total_memory(),
        "stage_threads"=>p.settings["run"]["threads"],
        "driver_threads"=>Threads.nthreads(),
        "python"=>command_info(python("--version")),
        "python_packages"=>command_info(python("-m", "pip", "freeze")),
        "latex"=>command_info(`latex --version`),
        "dvipng"=>command_info(`dvipng --version`),
        "git_commit"=>command_info(`git rev-parse HEAD`),
        "git_status"=>command_info(`git status --porcelain`),
    )
    open(io->JSON3.pretty(io, info), audit(p, "environment.json"), "w")
end
end
