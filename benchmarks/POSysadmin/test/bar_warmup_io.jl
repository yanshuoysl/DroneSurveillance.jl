function read_warmup(path, model, evaluation_seed, trajectories, steps)
    isfile(path) || throw(ArgumentError("missing $path. Run the LUI benchmark to export the warm-up trajectories"))
    lines = readlines(path)
    isempty(lines) || first(lines) == WARMUP_HEADER || throw(ArgumentError("invalid warm-up header in $path"))
    length(lines) >= 1 + trajectories * steps ||
        throw(ArgumentError("$path has fewer than $trajectories complete warm-up trajectories"))
    replay = [Tuple{Int,Int}[] for _ in 1:trajectories]
    for trajectory in 1:trajectories, step in 1:steps
        row = split(lines[1 + (trajectory - 1) * steps + step], ',')
        length(row) == 5 || throw(ArgumentError("invalid warm-up record in $path"))
        seed, recorded_trajectory, recorded_step, a, o = parse.(Int, row)
        (seed, recorded_trajectory, recorded_step) == (evaluation_seed, trajectory, step) ||
            throw(ArgumentError("warm-up seed or step order does not match $path"))
        POMDPs.actionindex(model, a)
        POMDPs.obsindex(model, o)
        push!(replay[trajectory], (a, o))
    end
    return replay
end

function warmup_loader(model::SysAdminPOMDP, settings, config_path)
    learning = get(settings, "learning", Dict())
    learning isa AbstractDict || throw(ArgumentError("[learning] must be a TOML table"))
    trajectories = get(learning, "trajectories", 0)
    trajectories isa Int && trajectories >= 0 ||
        throw(ArgumentError("[learning].trajectories must be a nonnegative integer"))
    trajectories == 0 && return nothing
    directory = get(learning, "data_directory", "")
    directory isa AbstractString && !isempty(strip(directory)) ||
        throw(ArgumentError("[learning].data_directory must point to a LUI output batch"))
    source = abspath(dirname(config_path), directory)
    config = TOML.parsefile(joinpath(source, "config.toml"))
    domain = get(config, "model", Dict())
    (get(domain, "machines", 3), get(domain, "topology", "linear")) == (model.n, string(model.topology)) ||
        throw(ArgumentError("warm-up batch and evaluation must use the same machine count and topology"))
    trajectories <= get(get(config, "learning", Dict()), "trajectories", 20) ||
        throw(ArgumentError("the LUI batch was configured with fewer than $trajectories training trajectories"))
    experiment = get(config, "experiment", Dict())
    source_steps = get(experiment, "steps", DEFAULT_HORIZON)
    first_seed = get(experiment, "simulation_seed", 42)
    source_trials = get(experiment, "trials", 1)
    return function (seed)
        trial = seed - first_seed + 1
        1 <= trial <= source_trials ||
            throw(ArgumentError("no LUI warm-up trial for evaluation seed $seed"))
        folder = "trial_$(lpad(trial, 4, '0'))"
        path = joinpath(source, folder, "warmup.csv")
        training_seconds = @elapsed begin
            replay = read_warmup(path, model, seed, trajectories, source_steps)
            training_counts = fit_warmup_counts(model, replay)
        end
        metrics = (; training_trajectories=trajectories, training_steps=sum(length, replay), training_seconds)
        return (; planning=(; training_counts), metrics)
    end
end
