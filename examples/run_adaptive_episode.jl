if !isdefined(@__MODULE__, :run_adaptive_example)
    include(joinpath(@__DIR__, "run_adaptive.jl"))
end

const DEFAULT_BAR_POMDP_EPISODE_CONFIG =
    normpath(joinpath(@__DIR__, "..", "config", "bar_pomdp_episode.toml"))

function adaptive_batch_settings(path)
    config_path = abspath(path)
    document = TOML.parsefile(config_path)
    experiment = check_config_keys(pop!(document, "experiment", Dict()),
        ("episodes", "output_directory"), "[experiment]")
    episodes = config_value(experiment, "episodes", Int, 100)
    episodes > 0 || throw(ArgumentError("episodes must be positive"))

    # Validate the episode template with the same loader as run_adaptive.jl.
    template = mktempdir() do temporary
        template_path = joinpath(temporary, "episode.toml")
        open(template_path, "w") do file
            TOML.print(file, document)
        end
        load_adaptive_config(template_path)
    end
    # The current runner seeds its particle filter with seed + 1.
    template.seed <= typemax(Int) - episodes ||
        throw(ArgumentError("episode seeds and particle seeds must fit in Int"))
    output = get!(document, "output", Dict{String,Any}())
    episode_output = config_value(output, "directory", String, DEFAULT_ADAPTIVE_OUTPUT)
    batch_output = config_value(experiment, "output_directory", String, episode_output)
    isempty(strip(batch_output)) && throw(ArgumentError("experiment output_directory must be nonempty"))
    output_root = abspath(dirname(config_path), batch_output)
    return (; document,template,episodes,output_root)
end

"""Run independent BAR-POMDP episodes with the configured fault budget and schedule."""
function run_adaptive_experiment(path=DEFAULT_BAR_POMDP_EPISODE_CONFIG)
    (; document,template,episodes,output_root) = adaptive_batch_settings(path)
    mkpath(output_root)
    directory = mktempdir(output_root; prefix="bar_pomdp_batch_", cleanup=false)
    document["output"]["directory"] = joinpath(directory, "episodes")
    simulation = get!(document, "simulation", Dict{String,Any}())
    episodes_path = joinpath(directory, "episodes.csv")
    summary_path = joinpath(directory, "summary.csv")
    println("Experiment output directory: ", directory)

    successes = 0
    total_wall_seconds = 0.0
    mktempdir() do temporary
        episode_config = joinpath(temporary, "episode.toml")
        open(episodes_path, "w") do csv
            println(csv, "episode,simulation_seed,success,termination,steps,total_reward,episode_wall_seconds,scheduled_fault_steps,realized_fault_steps,realized_fault_actions,run_folder")
            flush(csv)
            for episode in 1:episodes
                seed = template.seed + (episode - 1)
                simulation["seed"] = seed
                open(episode_config, "w") do file
                    TOML.print(file, document)
                end
                println("Running episode ", episode, "/", episodes, " with seed ", seed)
                flush(stdout)
                result = run_adaptive_example(["--config", episode_config]; io=nothing)
                success = result.reason == :goal
                elapsed = result.timing.episode_wall_seconds
                successes += success
                total_wall_seconds += elapsed

                # A run can terminate before all scheduled faults have occurred.
                faults = [step.fault_event for step in result.history if step.fault_event !== nothing]
                println(csv, join((episode, seed, Int(success), result.reason, result.steps,
                    result.total_reward, elapsed, join(result.fault_steps, ';'),
                    join((fault.step for fault in faults), ';'),
                    join((fault.action for fault in faults), ';'),
                    basename(result.output_directory)), ','))
                flush(csv)
                println("Episode ", episode, "/", episodes, " ended with ", result.reason,
                    " in ", round(elapsed;digits=3), " s")
            end
        end
    end

    success_rate = successes / episodes
    average_wall_seconds = total_wall_seconds / episodes
    open(summary_path, "w") do csv
        println(csv, "episodes,successes,failures,success_rate,average_episode_wall_seconds")
        println(csv, join((episodes, successes, episodes - successes, success_rate, average_wall_seconds), ','))
    end
    println("Successes: ", successes, "/", episodes, ". Average episode time: ",
        round(average_wall_seconds;digits=3), " s")
    println("Saved episode results to ", episodes_path)
    println("Saved summary to ", summary_path)
    return (; episodes_path,summary_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if isempty(ARGS)
        run_adaptive_experiment()
    elseif length(ARGS) == 2 && ARGS[1] == "--config"
        run_adaptive_experiment(ARGS[2])
    else
        throw(ArgumentError("usage: julia --project=. examples/run_adaptive_episode.jl [--config PATH]"))
    end
end
