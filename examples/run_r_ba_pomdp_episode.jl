if !isdefined(@__MODULE__, :run_r_ba_pomcp_example)
    include(joinpath(@__DIR__, "run_r_ba_pomcp.jl"))
end

function r_ba_fault_description(history)
    descriptions = String[]
    for record in history
        fault = record.fault_event
        fault === nothing && continue
        action = replace(string(DroneSurveillanceAdaptive.action_name(fault.action)), '_' => ' ')
        push!(descriptions, "Step $(fault.step) — $action failed")
    end
    return isempty(descriptions) ? "No fault occurred" : join(descriptions, ". ")
end

function run_r_ba_pomcp_experiment(path::AbstractString)
    config_path = abspath(path)
    settings = TOML.parsefile(config_path)
    check_config_keys(settings,
        ("experiment", "model", "planning", "filtering", "simulation", "faults", "output"), "config")
    experiment = check_config_keys(pop!(settings, "experiment", Dict()),
        ("episodes", "output_directory"), "[experiment]")
    episodes = config_value(experiment, "episodes", Int, 100)
    episodes > 0 || throw(ArgumentError("episodes must be positive"))

    simulation = get!(settings, "simulation", Dict{String,Any}())
    planning = get!(settings, "planning", Dict{String,Any}())
    output = get!(settings, "output", Dict{String,Any}())
    first_simulation_seed = config_value(simulation, "seed", Int, 42)
    first_planner_seed = config_value(planning, "seed", Int, 1)
    for seed in (first_simulation_seed, first_planner_seed)
        0 <= seed <= typemax(Int) - (episodes - 1) ||
            throw(ArgumentError("episode seeds must be nonnegative and fit in Int"))
    end

    episode_output_path = config_value(output, "directory", String, DEFAULT_ADAPTIVE_OUTPUT)
    batch_output_path = config_value(experiment, "output_directory", String,
        joinpath(episode_output_path, "r_ba_pomcp_experiments"))
    for (name, value) in (("[output].directory", episode_output_path),
                          ("[experiment].output_directory", batch_output_path))
        isempty(strip(value)) && throw(ArgumentError("$name must be nonempty"))
    end
    output_root = abspath(dirname(config_path), batch_output_path)
    mkpath(output_root)
    directory = mktempdir(output_root; prefix="r_ba_pomcp_batch_", cleanup=false)
    output["directory"] = joinpath(directory, "episodes")
    episodes_path = joinpath(directory, "episodes.csv")
    summary_path = joinpath(directory, "summary.csv")
    println("Experiment output directory: ", directory)

    successes = 0
    total_wall_seconds = 0.0
    total_planning_seconds = 0.0
    trials_with_steps = 0
    sum_trial_core_wall_means = 0.0
    mktempdir() do temporary
        episode_config = joinpath(temporary, "episode.toml")
        open(episodes_path, "w") do csv
            println(csv, "episode,simulation_seed,planner_seed,success,termination,steps,total_reward,episode_wall_seconds,planning_seconds,run_folder,scheduled_fault_steps,fault_description,core_wall_seconds_per_step,simulations_completed")
            flush(csv)
            for episode in 1:episodes
                simulation_seed = first_simulation_seed + (episode - 1)
                planner_seed = first_planner_seed + (episode - 1)
                simulation["seed"] = simulation_seed
                planning["seed"] = planner_seed
                open(episode_config, "w") do file
                    TOML.print(file, settings)
                end

                println("Running episode ", episode, "/", episodes, " with simulation seed ", simulation_seed)
                result = run_r_ba_pomcp_example(episode_config; io=nothing)
                success = result.reason == :goal
                # Use the simulator's wall time from the episode loop through termination.
                wall_seconds = result.timing.episode_wall_seconds
                planning_seconds = result.timing.planning_seconds
                core_wall_seconds_per_step = nothing
                if result.steps > 0
                    core_wall_seconds_per_step = result.timing.core_wall_seconds / result.steps
                    trials_with_steps += 1
                    sum_trial_core_wall_means += core_wall_seconds_per_step
                end
                successes += success
                total_wall_seconds += wall_seconds
                total_planning_seconds += planning_seconds
                println(csv, join((episode, simulation_seed, planner_seed, Int(success),
                    result.reason, result.steps, result.total_reward, wall_seconds, planning_seconds,
                    basename(result.output_directory), join(result.fault_steps, ' '),
                    r_ba_fault_description(result.history), something(core_wall_seconds_per_step, ""),
                    result.simulations_completed), ','))
                flush(csv)
                println("Episode ", episode, "/", episodes, " ended with ", result.reason,
                    " in ", round(wall_seconds; digits=3), " s")
            end
        end
    end

    success_rate = successes / episodes
    average_episode_wall_seconds = total_wall_seconds / episodes
    average_planning_seconds = total_planning_seconds / episodes
    mean_trial_step_core_wall_seconds = iszero(trials_with_steps) ? nothing :
        sum_trial_core_wall_means / trials_with_steps
    open(summary_path, "w") do csv
        println(csv, "episodes,successes,failures,success_rate,average_episode_wall_seconds,average_planning_seconds,mean_trial_step_core_wall_seconds")
        println(csv, join((episodes, successes, episodes - successes, success_rate,
            average_episode_wall_seconds, average_planning_seconds,
            something(mean_trial_step_core_wall_seconds, "")), ','))
    end
    println("Successes: ", successes, "/", episodes, ". Average episode time: ",
        round(average_episode_wall_seconds; digits=3), " s")
    println("Saved summary to ", summary_path)
    return (; episodes_path, summary_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) != 2 || ARGS[1] != "--config"
        println(stderr, "Usage: julia --project=. examples/run_r_ba_pomdp_episode.jl --config PATH")
        exit(2)
    end
    run_r_ba_pomcp_experiment(ARGS[2])
end
