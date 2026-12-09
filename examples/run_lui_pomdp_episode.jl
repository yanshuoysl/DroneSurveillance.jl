if !isdefined(@__MODULE__, :run_lui_experiment)
    include(joinpath(@__DIR__, "run_lui_pomdp.jl"))
end

const DEFAULT_LUI_EPISODE_CONFIG =
    normpath(joinpath(@__DIR__, "..", "config", "lui_pomdp_episode.toml"))

function lui_core_wall_seconds(path)
    # timing.json is emitted by save_adaptive_output with a numeric phase total.
    field = match(r"\"core_wall_seconds\"\s*:\s*([^,}]+)", read(path, String))
    field === nothing && throw(ArgumentError("missing core_wall_seconds in $path"))
    return parse(Float64, field[1])
end

function write_lui_csv_metrics(path, header, rows, metric_columns, metrics)
    # Replace previously computed columns when reporting on an existing batch.
    kept = findall(column -> column ∉ metric_columns, header)
    open(path, "w") do csv
        println(csv, join((header[kept]..., metric_columns...), ','))
        for (row, values) in zip(rows, metrics)
            println(csv, join((row[kept]..., something.(values, "")...), ','))
        end
    end
end

function lui_episode_planning_summary(results)
    episode_csv = split.(readlines(results.episodes_path), ','; keepempty=true)
    columns = first(episode_csv)
    rows = @view episode_csv[2:end]
    steps_column = findfirst(==("steps"), columns)
    planning_column = findfirst(==("planning_seconds"), columns)
    folder_column = findfirst(==("run_folder"), columns)
    episode_root = joinpath(dirname(results.episodes_path), "episodes")

    trials_with_steps = 0
    sum_trial_means = 0.0
    sum_trial_core_means = 0.0
    episode_metrics = map(rows) do row
        steps = parse(Int, row[steps_column])
        timing_path = joinpath(episode_root, row[folder_column], "timing.json")
        core_seconds = lui_core_wall_seconds(timing_path)
        core_step_seconds = iszero(steps) ? nothing : core_seconds / steps
        if core_step_seconds !== nothing
            sum_trial_means += parse(Float64, row[planning_column]) / steps
            sum_trial_core_means += core_step_seconds
            trials_with_steps += 1
        end
        return (core_seconds, core_step_seconds)
    end
    mean_step_seconds = iszero(trials_with_steps) ? nothing : sum_trial_means / trials_with_steps
    mean_core_step_seconds = iszero(trials_with_steps) ? nothing : sum_trial_core_means / trials_with_steps

    summary_header, summary_row = split.(readlines(results.summary_path), ','; keepempty=true)
    average_planning_column = findfirst(==("average_planning_seconds"), summary_header)
    mean_episode_seconds = parse(Float64, summary_row[average_planning_column])
    write_lui_csv_metrics(results.episodes_path, columns, rows,
        ("core_wall_seconds", "core_wall_seconds_per_step"), episode_metrics)
    write_lui_csv_metrics(results.summary_path, summary_header, (summary_row,),
        ("trials_with_planning_steps", "mean_trial_step_planning_seconds", "mean_trial_step_core_wall_seconds"),
        ((trials_with_steps, mean_step_seconds, mean_core_step_seconds),))
    return (; mean_episode_seconds, mean_step_seconds, mean_core_step_seconds)
end

function run_lui_episode_experiment(path=DEFAULT_LUI_EPISODE_CONFIG; progress_io=stdout)
    results = run_lui_experiment(path; io=nothing, progress_io)
    planning = lui_episode_planning_summary(results)
    if progress_io !== nothing
        println(progress_io, "Average evaluation planning time per episode: ", planning.mean_episode_seconds, " s")
        if planning.mean_step_seconds !== nothing
            println(progress_io, "Mean per-trial planning time per action: ", planning.mean_step_seconds, " s")
            println(progress_io, "Mean per-trial core wall time per step: ", planning.mean_core_step_seconds, " s")
        end
        println(progress_io, "Summary: ", results.summary_path)
    end
    return (; results..., planning...)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if isempty(ARGS)
        run_lui_episode_experiment()
    elseif length(ARGS) == 2 && ARGS[1] == "--config"
        run_lui_episode_experiment(ARGS[2])
    else
        throw(ArgumentError("usage: julia --project=. examples/run_lui_pomdp_episode.jl [--config PATH]"))
    end
end
