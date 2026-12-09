if !isdefined(@__MODULE__, :LUIPOMDP)
    include(joinpath(@__DIR__, "..", "src", "LUIPOMDP.jl"))
end
using .LUIPOMDP
using Random: MersenneTwister
import .DroneSurveillanceAdaptive as DS

if !isdefined(@__MODULE__, :load_adaptive_config)
    include(joinpath(@__DIR__, "adaptive_config.jl"))
end
if !isdefined(@__MODULE__, :save_adaptive_output)
    include(joinpath(@__DIR__, "adaptive_output.jl"))
end

const DEFAULT_LUI_CONFIG = normpath(joinpath(@__DIR__, "..", "config", "lui_pomdp.toml"))
const LUI_REFERENCE_REVISION = "0db7f50bcfafd6da24359bd7cb829ffa73e6c97d"

function int_vector(value, name)
    value isa Vector && all(x -> x isa Int, value) ||
        throw(ArgumentError("$name must be an array of integers"))
    return Int.(value)
end

function lui_grid_pair(value, name)
    entries = int_vector(value, name)
    length(entries) == 2 || throw(ArgumentError("$name must have two entries"))
    return Tuple(entries)
end

function load_lui_config(path)
    config_path = abspath(path)
    document = TOML.parsefile(config_path)
    check_config_keys(document,
        ("experiment", "learning", "planning", "simulation", "faults", "model", "output"), "config")
    section(name, keys) = check_config_keys(get(document, name, Dict()), keys, "[$name]")
    experiment = section("experiment", ("episodes",))
    learning = section("learning", ("trajectories", "seed", "epsilon", "prior_strength",
        "strength_cap", "exploration_weight", "semantics"))
    planning = section("planning", ("seed",))
    simulation = section("simulation", ("seed", "episode_horizon"))
    faults = section("faults", ("max_faults", "steps", "actions"))
    grid = section("model", ("size", "region_A", "region_B", "initial_heading", "obstacles"))
    output = section("output", ("directory", "generate_gif", "generate_jpgs"))
    episodes = config_value(experiment, "episodes", Int, 1)
    trajectories = config_value(learning, "trajectories", Int, 20)
    episodes > 0 && trajectories >= 0 || throw(ArgumentError("invalid episode or trajectory count"))
    H = config_value(simulation, "episode_horizon", Int, 150)
    H >= 0 || throw(ArgumentError("episode horizon must be nonnegative"))
    training_seed = config_value(learning, "seed", Int, 100_042)
    planner_seed = config_value(planning, "seed", Int, 1)
    simulation_seed = config_value(simulation, "seed", Int, 42)
    all(seed -> 0 <= seed <= typemax(Int) - (episodes - 1), (training_seed, planner_seed, simulation_seed)) ||
        throw(ArgumentError("trial seeds must be nonnegative and fit in Int"))
    max_faults = config_value(faults, "max_faults", Int, 2)
    schedule(key) = haskey(faults, key) ? int_vector(faults[key], key) : nothing
    fault_steps, fault_actions = schedule("steps"), schedule("actions")
    # Validate fixtures before the experiment writes any files.
    DS.HiddenFaultEnvironment(H, max_faults; fault_steps, fault_actions,
        schedule_rng=MersenneTwister(0), fault_rng=MersenneTwister(0))

    size = lui_grid_pair(get(grid, "size", [5, 5]), "size")
    start = lui_grid_pair(get(grid, "region_A", [1, 1]), "region_A")
    goal = lui_grid_pair(get(grid, "region_B", collect(size)), "region_B")
    inside(pos) = all(1 <= pos[i] <= size[i] for i in 1:2)
    all(>(0), size) && inside(start) && inside(goal) || throw(ArgumentError("invalid grid or start/goal"))
    default_obstacles = inside((3, 5)) && (3, 5) ∉ (start, goal) ? [[3, 5]] : []
    cells = config_value(grid, "obstacles", Vector, default_obstacles)
    obstacles = DS.DSPos[lui_grid_pair(cell, "obstacle") for cell in cells]
    heading = config_value(grid, "initial_heading", Int, 0)
    heading in DS.HEADINGS || throw(ArgumentError("invalid initial heading"))
    pomdp = DS.DroneSurveillancePOMDP(; size, region_A=DS.DSPos(start), region_B=DS.DSPos(goal),
        initial_heading=heading, obstacles)
    options = LUIOptions(
        epsilon=config_value(learning, "epsilon", Real, 1e-4),
        strength=lui_grid_pair(get(learning, "prior_strength", [5, 10]), "prior_strength"),
        strength_cap=lui_grid_pair(get(learning, "strength_cap", fill(typemax(Int), 2)), "strength_cap"),
        exploration_weight=config_value(learning, "exploration_weight", Real, 0.8),
        semantics=Symbol(config_value(learning, "semantics", String, "paper")))
    model = LUIModel(pomdp; max_faults, options)
    directory = config_value(output, "directory", String, DEFAULT_ADAPTIVE_OUTPUT)
    isempty(strip(directory)) && throw(ArgumentError("output directory must be nonempty"))
    output_root = abspath(dirname(config_path), directory)
    generate_gif = config_value(output, "generate_gif", Bool, true)
    generate_jpgs = config_value(output, "generate_jpgs", Bool, generate_gif)
    return (; config_path, output_root, episodes, trajectories, H, training_seed, planner_seed,
        simulation_seed, model, fault_steps, fault_actions, generate_gif, generate_jpgs)
end

function save_lui_model(path, learner)
    estimator = learner.estimator
    model = estimator.model
    learned = map(sort!(collect(keys(estimator.accumulated)))) do i
        state, action = divrem(i - 1, DS.N_ACTIONS) .+ (1, 1)
        s = model.states[state]
        row = estimator.rows[i]
        successors = [model.states[j] for j in model.destinations[i]]
        return (; source=DS.configuration_record(s.config), mode=s.mode, action, row.lower, row.upper,
            row.strength, counts=estimator.accumulated[i],
            successors=[(; config=DS.configuration_record(sp.config), sp.mode) for sp in successors])
    end
    open(path, "w") do file
        DS.episode_json(file, (; reference_revision=LUI_REFERENCE_REVISION, model.options.semantics,
            model.options.epsilon, model.options.strength, model.options.strength_cap, learned))
        println(file)
    end
end

function run_lui_trial(settings, directory, trial; io)
    (; H, model, fault_steps, fault_actions, generate_gif, generate_jpgs) = settings
    simulation = (; fault_steps, fault_actions)
    simulation_seed = settings.simulation_seed + trial - 1
    planner_seed = settings.planner_seed + trial - 1
    training_seed = settings.training_seed + trial - 1
    learner = LUILearner(model, H)

    training_path = joinpath(directory, "training_trajectories.csv")
    curve_path = joinpath(directory, "learning_curve.csv")
    open(training_path, "w") do training
        open(curve_path, "w") do curve
            println(training, "trajectory,simulation_seed,planner_seed,termination,steps,total_reward")
            println(curve, "epoch,trajectories,transitions,uncertain_samples,learned_rows,policy_seconds,mdp_robust_value,mdp_optimistic_value,termination,steps,total_reward")
            on_trajectory(record) = begin
                println(training, join(Tuple(record), ','))
                flush(training)
            end
            on_checkpoint(metrics, current) = begin
                evaluation = simulate_lui(current; simulation..., seed=simulation_seed, planner_seed)
                println(curve, join((Tuple(metrics)..., evaluation.reason, evaluation.steps,
                    evaluation.total_reward), ','))
                flush(curve)
            end
            learn!(learner; trajectories=settings.trajectories, seed=training_seed, planner_seed,
                on_trajectory, on_checkpoint, simulation...)
        end
    end
    save_lui_model(joinpath(directory, "learned_intervals.json"), learner)
    log_path = joinpath(directory, "episode.jsonl")
    reward_csv_path = joinpath(directory, "rewards.csv")
    reward_chart_path = joinpath(directory, "rewards.svg")
    return open(joinpath(directory, "console.log"), "w") do console_file
        console = AdaptiveEpisodeConsole(console_file, io)
        result = open(log_path, "w") do log_file
            open(reward_csv_path, "w") do reward_io
                logger = DS.EpisodeLogger(console, log_file; details=false)
                simulate_lui(learner; simulation..., seed=simulation_seed, planner_seed, logger, reward_io)
            end
        end
        DS.save_reward_chart(reward_chart_path, result.history)
        episode = (; result..., log_path, reward_csv_path, reward_chart_path)
        artifacts = save_adaptive_output(model.pomdp, episode, directory, console; generate_gif, generate_jpgs)
        return (; episode..., artifacts..., simulation_seed, planner_seed, training_seed,
            epochs=learner.epochs, training_steps=learner.transitions)
    end
end

function run_lui_experiment(path=DEFAULT_LUI_CONFIG; io=stdout, progress_io=stdout)
    settings = load_lui_config(path)
    load_adaptive_renderer(settings.generate_gif, settings.generate_jpgs)
    mkpath(settings.output_root)
    directory = mktempdir(settings.output_root; prefix="lui_pomdp_batch_", cleanup=false)
    cp(settings.config_path, joinpath(directory, "config.toml"))
    episode_root = mkpath(joinpath(directory, "episodes"))
    episodes_path = joinpath(directory, "episodes.csv")
    summary_path = joinpath(directory, "summary.csv")
    successes = 0
    wall_seconds = 0.0
    planning_seconds = 0.0
    open(episodes_path, "w") do csv
        println(csv, "episode,simulation_seed,planner_seed,training_seed,success,termination,steps,total_reward,episode_wall_seconds,planning_seconds,training_trajectories,training_steps,learning_epochs,run_folder,scheduled_fault_steps,faults_activated")
        for i in 1:settings.episodes
            progress_io === nothing || println(progress_io, "Running LUI-POMDP trial ", i, "/", settings.episodes)
            folder = "trial_$(lpad(i, 4, '0'))"
            result = run_lui_trial(settings, mkpath(joinpath(episode_root, folder)), i; io)
            success = result.reason == :goal
            successes += success
            wall_seconds += result.timing.episode_wall_seconds
            planning_seconds += result.timing.planning_seconds
            println(csv, join((i, result.simulation_seed, result.planner_seed, result.training_seed,
                Int(success), result.reason, result.steps, result.total_reward, result.timing.episode_wall_seconds,
                result.timing.planning_seconds, settings.trajectories, result.training_steps, result.epochs,
                folder, join(result.fault_steps, ' '), count(s -> s.fault_event !== nothing, result.history)), ','))
            flush(csv)
        end
    end
    trials = settings.episodes
    open(summary_path, "w") do csv
        println(csv, "episodes,successes,failures,success_rate,average_episode_wall_seconds,average_planning_seconds")
        println(csv, join((trials, successes, trials - successes, successes / trials,
            wall_seconds / trials, planning_seconds / trials), ','))
    end
    progress_io === nothing || println(progress_io, "Saved LUI-POMDP experiment to ", directory)
    return (; directory, episodes_path, summary_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if isempty(ARGS)
        run_lui_experiment()
    elseif length(ARGS) == 2 && ARGS[1] == "--config"
        run_lui_experiment(ARGS[2])
    else
        throw(ArgumentError("usage: julia --project=. examples/run_lui_pomdp.jl [--config PATH]"))
    end
end
