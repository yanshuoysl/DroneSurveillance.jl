include(joinpath(@__DIR__, "run_car_mcts.jl"))

const DEFAULT_CAR_MCTS_EPISODE_CONFIG =
    normpath(joinpath(@__DIR__, "..", "config", "car_mcts_episode.toml"))

function load_car_mcts_experiment(path)
    config_path = abspath(path)
    document = TOML.parsefile(config_path)
    experiment = check_config_keys(pop!(document, "experiment", Dict()),
        ("episodes", "bar_pomcp_config"), "[experiment]")
    episodes = config_value(experiment, "episodes", Int, 100)
    episodes > 0 || throw(ArgumentError("episodes must be positive"))
    bar_path = abspath(dirname(config_path),
        config_value(experiment, "bar_pomcp_config", String, "bar_pomcp_episode.toml"))
    bar_config = TOML.parsefile(bar_path)
    for (name, keys) in (("simulation", ("episode_horizon", "seed")),
                         ("faults", ("max_faults", "steps", "actions")))
        paired = check_config_keys(get(bar_config, name, Dict()), keys, "BAR-POMCP [$name]")
        overrides = check_config_keys(get(document, name, Dict()), keys, "[$name]")
        document[name] = merge(paired, overrides)
    end
    output = check_config_keys(get!(document, "output", Dict{String,Any}()),
        ("directory", "generate_gif", "generate_jpgs"), "[output]")
    directory = config_value(output, "directory", String, DEFAULT_ADAPTIVE_OUTPUT)
    isempty(strip(directory)) && throw(ArgumentError("[output].directory must be nonempty"))
    output["directory"] = abspath(dirname(config_path), directory)
    # Reuse the single-episode runner's TOML validation and defaults.
    settings = mktemp() do resolved_path, file
        TOML.print(file, document)
        flush(file)
        load_car_mcts_config(resolved_path)
    end
    for seed in (settings.simulation_seed, settings.planner_seed)
        0 <= seed <= typemax(Int) - (episodes - 1) ||
            throw(ArgumentError("episode seeds must be nonnegative and fit in Int"))
    end
    return episodes, settings
end

function car_mcts_episode_metrics(summary, directory)
    header, row = split(chomp(summary), '\n')
    columns = Dict(zip(split(header, ','), split(row, ',')))
    schedule = open(joinpath(directory, "episode.jsonl")) do log
        for line in eachline(log)
            startswith(line, "{\"event\":\"start\"") || continue
            steps = match(r"\"fault_steps\"\s*:\s*\[([^\]]*)\]", line)
            steps === nothing && break
            return join(strip.(split(steps[1], ','; keepempty=false)), ' ')
        end
        error("Missing fault schedule in $(joinpath(directory, "episode.jsonl"))")
    end
    steps = parse(Int, columns["steps"])
    planning_seconds = parse(Float64, columns["planning_seconds"])
    timing_path = joinpath(directory, "timing.json")
    field = match(r"\"core_wall_seconds\"\s*:\s*([^,}]+)", read(timing_path, String))
    field === nothing && throw(ArgumentError("missing core_wall_seconds in $timing_path"))
    core_wall_seconds = parse(Float64, field[1])
    average_step_planning_seconds = iszero(steps) ? nothing : planning_seconds / steps
    core_wall_seconds_per_step = iszero(steps) ? nothing : core_wall_seconds / steps
    return (; termination=columns["termination"], steps, reward=parse(Float64, columns["total_reward"]),
        average_step_planning_seconds, core_wall_seconds_per_step,
        faults_activated=parse(Int, columns["faults_activated"]), schedule)
end

function run_car_mcts_experiment(path=DEFAULT_CAR_MCTS_EPISODE_CONFIG)
    episodes, settings = load_car_mcts_experiment(path)
    mkpath(settings.output_directory)
    directory = mktempdir(settings.output_directory; prefix="car_mcts_batch_", cleanup=false)
    episode_root = mkpath(joinpath(directory, "episodes"))
    episodes_path = joinpath(directory, "episodes.csv")
    summary_path = joinpath(directory, "summary.csv")
    println("CAR-MCTS experiment output directory: ", directory)
    successes = 0
    trials_with_steps = 0
    sum_trial_planning_means = 0.0
    sum_trial_core_wall_means = 0.0
    episode_output = IOBuffer()
    format_step_time(seconds) = seconds === nothing ? "unavailable" : string(round(seconds; digits=6), " s")

    open(episodes_path, "w") do csv
        println(csv, "episode,simulation_seed,planner_seed,success,termination,steps,total_reward,average_step_planning_seconds,run_folder,scheduled_fault_steps,faults_activated,core_wall_seconds_per_step")
        flush(csv)
        for episode in 1:episodes
            simulation_seed = settings.simulation_seed + (episode - 1)
            planner_seed = settings.planner_seed + (episode - 1)
            existing_runs = readdir(episode_root)
            println("Running CAR-MCTS episode ", episode, "/", episodes, " with simulation seed ", simulation_seed)
            run_car_mcts(; settings..., episodes=1, simulation_seed, planner_seed,
                output_directory=episode_root, io=episode_output)
            folder = only(setdiff(readdir(episode_root), existing_runs))
            metrics = car_mcts_episode_metrics(String(take!(episode_output)), joinpath(episode_root, folder))
            success = metrics.termination == "goal"
            successes += success
            trial_mean = metrics.average_step_planning_seconds
            if trial_mean !== nothing
                trials_with_steps += 1
                sum_trial_planning_means += trial_mean
                sum_trial_core_wall_means += metrics.core_wall_seconds_per_step
            end
            println(csv, join((episode, simulation_seed, planner_seed, Int(success), metrics.termination,
                metrics.steps, metrics.reward, something(trial_mean, ""), folder,
                metrics.schedule, metrics.faults_activated, something(metrics.core_wall_seconds_per_step, "")), ','))
            flush(csv)
            println("Episode ", episode, "/", episodes, " ended with ", metrics.termination,
                " | average step planning time ", format_step_time(trial_mean))
        end
    end

    success_rate = successes / episodes
    mean_trial_step_planning_seconds = iszero(trials_with_steps) ? nothing : sum_trial_planning_means / trials_with_steps
    mean_trial_step_core_wall_seconds = iszero(trials_with_steps) ? nothing : sum_trial_core_wall_means / trials_with_steps
    open(summary_path, "w") do csv
        println(csv, "episodes,successes,failures,success_rate,trials_with_planning_steps,mean_trial_step_planning_seconds,mean_trial_step_core_wall_seconds")
        println(csv, join((episodes, successes, episodes - successes, success_rate, trials_with_steps,
            something(mean_trial_step_planning_seconds, ""), something(mean_trial_step_core_wall_seconds, "")), ','))
    end
    println("Successes: ", successes, "/", episodes, ". Mean step planning time across trials: ",
        format_step_time(mean_trial_step_planning_seconds))
    println("Mean core wall time per step across trials: ", format_step_time(mean_trial_step_core_wall_seconds))
    println("Saved summary to ", summary_path)
    return (; episodes_path, summary_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if isempty(ARGS)
        run_car_mcts_experiment()
    elseif length(ARGS) == 2 && ARGS[1] == "--config"
        run_car_mcts_experiment(ARGS[2])
    else
        throw(ArgumentError("usage: julia --project=. examples/run_car_mcts_episode.jl [--config PATH]"))
    end
end
