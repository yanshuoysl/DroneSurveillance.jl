# julia --project=. examples/run_car_mcts.jl --config config/car_mcts.toml
if abspath(PROGRAM_FILE) == @__FILE__
    println(stderr, "Loading CAR-MCTS and simulator dependencies")
    flush(stderr)
end
if !isdefined(@__MODULE__, :CARMCTS)
    include(joinpath(@__DIR__, "..", "src", "CARMCTS.jl"))
end
import .CARMCTS
import .DroneSurveillanceAdaptive as DS
if !isdefined(@__MODULE__, :load_adaptive_config)
    include(joinpath(@__DIR__, "adaptive_config.jl"))
end
if !isdefined(@__MODULE__, :save_adaptive_output)
    include(joinpath(@__DIR__, "adaptive_output.jl"))
end

const DEFAULT_CAR_MCTS_CONFIG = joinpath(@__DIR__, "..", "config", "car_mcts.toml")

function car_mcts_model(table)
    check_config_keys(table, ("size", "region_A", "region_B", "initial_heading", "obstacles"), "[model]")
    function grid_pair(value, name)
        value isa Vector && length(value) == 2 && all(x -> x isa Int, value) ||
            throw(ArgumentError("$name must be a pair of integers"))
        return DS.DSPos(value)
    end
    size = grid_pair(get(table, "size", [5, 5]), "size")
    start = grid_pair(get(table, "region_A", [1, 1]), "region_A")
    goal = grid_pair(get(table, "region_B", collect(size)), "region_B")
    all(pos -> all((1 .<= pos) .& (pos .<= size)), (start, goal)) ||
        throw(ArgumentError("start and goal must be inside the grid"))
    obstacles = config_value(table, "obstacles", Vector, [])
    return DS.DroneSurveillancePOMDP(; size=Tuple(size), region_A=start, region_B=goal,
        initial_heading=config_value(table, "initial_heading", Int, 0),
        obstacles=DS.DSPos[grid_pair(pos, "obstacle") for pos in obstacles])
end

function load_car_mcts_config(path)
    document = TOML.parsefile(path)
    check_config_keys(document, ("experiment", "model", "planning", "filtering", "simulation", "faults", "output"), "config")
    section(name, keys) = check_config_keys(get(document, name, Dict()), keys, "[$name]")
    experiment = section("experiment", ("episodes",))
    plan = section("planning", ("lookahead", "budget", "radius", "seed", "particles"))
    filtering = section("filtering", ("particles",))
    simulation = section("simulation", ("episode_horizon", "seed"))
    faults = section("faults", ("max_faults", "steps", "actions"))
    output = section("output", ("directory", "generate_gif", "generate_jpgs"))
    directory = config_value(output, "directory", String, DEFAULT_ADAPTIVE_OUTPUT)
    isempty(strip(directory)) && throw(ArgumentError("[output].directory must be nonempty"))
    generate_gif = config_value(output, "generate_gif", Bool, true)
    function schedule(key)
        values = config_value(faults, key, Vector, nothing)
        isnothing(values) || all(x -> x isa Int, values) ||
            throw(ArgumentError("[faults].$key must contain integers"))
        return values
    end
    particle_budget(table) = get(table, "particles", "exact") == "exact" ? nothing :
        config_value(table, "particles", Int, nothing)
    return (; episodes=config_value(experiment, "episodes", Int, 1),
        model=haskey(document, "model") ? car_mcts_model(document["model"]) : adaptive_example_model(),
        horizon=config_value(plan, "lookahead", Int, 2), budget=config_value(plan, "budget", Int, 80),
        radius=config_value(plan, "radius", Real, 0.1), planner_seed=config_value(plan, "seed", Int, 1),
        particles=particle_budget(filtering), planning_particles=particle_budget(plan),
        episode_horizon=config_value(simulation, "episode_horizon", Int, 30),
        simulation_seed=config_value(simulation, "seed", Int, 42),
        max_faults=config_value(faults, "max_faults", Int, 2),
        fault_steps=schedule("steps"), fault_actions=schedule("actions"),
        output_directory=abspath(dirname(path), directory), generate_gif,
        generate_jpgs=config_value(output, "generate_jpgs", Bool, generate_gif))
end

"""Print one CSV record per episode. The default map and seed streams match
the BAR-POMCP example. Each episode starts a fresh planner and a fresh filter.
Use particles=nothing (CLI: --particles=exact) for exact real filtering.
Use planning_particles=nothing (CLI: --planning-particles=exact) for exact search beliefs.
Pass a custom simulator model or a fixed fault schedule as keywords or in TOML.
Each episode saves logs, rewards, timing, and optional media in a fresh run directory.
"""
function run_car_mcts(; episodes=1, horizon=2, budget=80, radius=0.1,
                      episode_horizon=30, max_faults=2, simulation_seed=42,
                      planner_seed=1, particles=128, planning_particles=nothing, fault_steps=nothing,
                      fault_actions=nothing, io=stdout,
                      model=adaptive_example_model(), output_directory=DEFAULT_ADAPTIVE_OUTPUT,
                      generate_gif::Bool=true, generate_jpgs::Bool=generate_gif, progress_io=nothing)
    episodes > 0 || throw(ArgumentError("episodes must be positive"))
    planning_size = something(planning_particles, "exact")
    println(io, "episode,simulation_seed,planner_seed,lookahead,budget,radius,particles,termination,steps,total_reward,faults_activated,certified_decisions,transition_draws,planning_seconds,planning_particles")
    flush(io)
    load_adaptive_renderer(generate_gif, generate_jpgs)
    mkpath(output_directory)
    for i in 1:episodes
        seed = simulation_seed + i - 1
        policy_seed = planner_seed + i - 1
        policy = CARMCTS.CARPolicy(model; horizon, budget, radius, particles, planning_particles, seed=policy_seed)
        directory = mktempdir(abspath(output_directory);
            prefix="car_mcts_seed$(seed)_H$(episode_horizon)_L$(horizon)_", cleanup=false)
        on_decision = if progress_io !== nothing
            println(progress_io, "Starting CAR-MCTS episode ", i, "/", episodes, " | up to ",
                episode_horizon, " steps | lookahead ", horizon, " | budget ", budget,
                " | planning particles ", planning_size)
            println(progress_io, "CAR-MCTS output directory: ", directory)
            flush(progress_io)
            (step, decision) -> begin
                println(progress_io, "CAR-MCTS step ", step, "/", episode_horizon,
                    " | action ", DS.action_name(decision.action), " | draws ", decision.samples,
                    "/", budget)
                flush(progress_io)
            end
        end
        log_path = joinpath(directory, "episode.jsonl")
        reward_csv_path = joinpath(directory, "rewards.csv")
        reward_chart_path = joinpath(directory, "rewards.svg")
        open(joinpath(directory, "console.log"), "w") do console
            println(console, "CAR-MCTS output directory: ", directory)
            episode = open(log_path, "w") do log_file
                open(reward_csv_path, "w") do reward_io
                    logger = DS.EpisodeLogger(console, log_file)
                    CARMCTS.simulate_car_mcts(policy; H=episode_horizon, N_f=max_faults, seed,
                        fault_steps, fault_actions, on_decision, logger, reward_io)
                end
            end
            faults = count(step -> !isnothing(step.fault_event), episode.history)
            certified = count(d -> d.certified, episode.decisions)
            draws = sum((d.samples for d in episode.decisions); init=0)
            println(io, join((i, seed, policy_seed, horizon, budget, radius, something(particles, "exact"),
                episode.reason, episode.steps, episode.total_reward, faults, certified, draws,
                episode.timing.planning_seconds, planning_size), ','))
            flush(io)
            DS.save_reward_chart(reward_chart_path, episode.history)
            result = (; episode..., log_path, reward_csv_path, reward_chart_path)
            if progress_io !== nothing && (generate_gif || generate_jpgs)
                println(progress_io, "Rendering CAR-MCTS episode ", i, "/", episodes, " images")
                flush(progress_io)
            end
            artifacts = save_adaptive_output(model, result, directory, console; generate_gif, generate_jpgs)
            if progress_io !== nothing
                artifacts.gif_path === nothing || println(progress_io, "Saved CAR-MCTS GIF: ", artifacts.gif_path)
                artifacts.jpg_directory === nothing || println(progress_io, "Saved CAR-MCTS step JPGs: ", artifacts.jpg_directory)
                flush(progress_io)
            end
        end
    end
end

"""Run a TOML-configured benchmark. Explicit keywords override file settings."""
run_car_mcts(path::AbstractString; kwargs...) = run_car_mcts(; load_car_mcts_config(path)..., kwargs...)

function run_car_mcts_cli(args; io=stdout, progress_io=stderr)
    path = DEFAULT_CAR_MCTS_CONFIG
    options = Dict{Symbol,Any}()
    integer_options = (:episodes, :horizon, :budget, :episode_horizon, :max_faults,
                       :simulation_seed, :planner_seed, :particles, :planning_particles)
    i = 1
    while i <= length(args)
        arg = args[i]
        i += 1
        if arg == "--config"
            i <= length(args) || throw(ArgumentError("--config requires a TOML path"))
            path = args[i]
            i += 1
            continue
        end
        parsed = match(r"^--([a-z-]+)=(.+)$", arg)
        isnothing(parsed) && throw(ArgumentError("expected --option=value, got $arg"))
        key = Symbol(replace(parsed[1], '-' => '_'))
        if key == :config
            path = parsed[2]
            continue
        end
        options[key] = if key == :radius
            parse(Float64, parsed[2])
        elseif key in (:particles, :planning_particles) && parsed[2] == "exact"
            nothing
        elseif key in integer_options
            parse(Int, parsed[2])
        else
            throw(ArgumentError("unknown CAR-MCTS option $arg"))
        end
    end
    run_car_mcts(path; io, progress_io, options...)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_car_mcts_cli(ARGS)
end
