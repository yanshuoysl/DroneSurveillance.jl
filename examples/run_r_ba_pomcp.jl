if !isdefined(@__MODULE__, :RBAPOMCP)
    include(joinpath(@__DIR__, "..", "src", "RBAPOMCP.jl"))
end
import .RBAPOMCP
import .DroneSurveillanceAdaptive

if !isdefined(@__MODULE__, :load_adaptive_config)
    include(joinpath(@__DIR__, "adaptive_config.jl"))
end
if !isdefined(@__MODULE__, :save_adaptive_output)
    include(joinpath(@__DIR__, "adaptive_output.jl"))
end

function ba_example_model(grid)
    DS = DroneSurveillanceAdaptive
    grid_pair(value, name) = if value isa Vector && length(value) == 2 && all(v -> v isa Int, value)
        DS.DSPos(value)
    else
        throw(ArgumentError("$name must be a pair of integers"))
    end
    size = grid_pair(get(grid, "size", [3, 3]), "size")
    start = grid_pair(get(grid, "region_A", [1, 1]), "region_A")
    goal = grid_pair(get(grid, "region_B", [1, size[2]]), "region_B")
    for pos in (start, goal)
        all((1 .<= pos) .& (pos .<= size)) || throw(ArgumentError("start and goal must be inside the grid"))
    end
    obstacles = config_value(grid, "obstacles", Vector, [])
    return DS.DroneSurveillancePOMDP(; size=Tuple(size), region_A=start, region_B=goal,
        obstacles=DS.DSPos[grid_pair(pos, "obstacle") for pos in obstacles],
        initial_heading=config_value(grid, "initial_heading", Int, 0))
end

function run_r_ba_pomcp_example(path::AbstractString; io=stdout)
    DS = DroneSurveillanceAdaptive
    config_path = abspath(path)
    document = TOML.parsefile(config_path)
    check_config_keys(document, ("model", "planning", "filtering", "simulation", "faults", "output"), "config")
    section(name, keys) = check_config_keys(get(document, name, Dict()), keys, "[$name]")
    plan = section("planning", ("simulations", "simulation_budget_mode", "simulation_time_budget_seconds",
        "lookahead", "seed", "exploration"))
    filtering = section("filtering", ("particles",))
    sim = section("simulation", ("episode_horizon", "seed"))
    faults = section("faults", ("max_faults", "steps", "actions"))
    output = section("output", ("directory", "generate_gif", "generate_jpgs"))
    grid = section("model", ("size", "region_A", "region_B", "initial_heading", "obstacles"))
    model = haskey(document, "model") ? ba_example_model(grid) : adaptive_example_model()
    policy = RBAPOMCP.RBAPolicy(model; simulations=config_value(plan, "simulations", Int, 384),
        simulation_budget_mode=Symbol(config_value(plan, "simulation_budget_mode", String, "simulations")),
        simulation_time_budget_seconds=config_value(plan, "simulation_time_budget_seconds", Real, 1.0),
        horizon=config_value(plan, "lookahead", Int, 10), seed=config_value(plan, "seed", Int, 1),
        exploration=config_value(plan, "exploration", Real, sqrt(2)),
        particles=config_value(filtering, "particles", Int, 128))

    H = config_value(sim, "episode_horizon", Int, 100)
    seed = config_value(sim, "seed", Int, 42)
    N_f = config_value(faults, "max_faults", Int, 2)
    schedule(key) = config_value(faults, key, Vector, nothing)
    steps, actions = schedule("steps"), schedule("actions")
    for entries in (steps, actions)
        entries === nothing || all(x -> x isa Int, entries) ||
            throw(ArgumentError("fault steps and actions must contain integers"))
    end

    output_dir = config_value(output, "directory", String, DEFAULT_ADAPTIVE_OUTPUT)
    isempty(strip(output_dir)) && throw(ArgumentError("output directory must be nonempty"))
    output_root = abspath(dirname(config_path), output_dir)
    generate_gif = config_value(output, "generate_gif", Bool, true)
    generate_jpgs = config_value(output, "generate_jpgs", Bool, generate_gif)
    load_adaptive_renderer(generate_gif, generate_jpgs)
    mkpath(output_root)
    directory = mktempdir(output_root; prefix="r_ba_pomcp_seed$(seed)_H$(H)_L$(policy.horizon)_", cleanup=false)
    log_path = joinpath(directory, "episode.jsonl")
    reward_csv_path = joinpath(directory, "rewards.csv")
    reward_chart_path = joinpath(directory, "rewards.svg")
    return open(joinpath(directory, "console.log"), "w") do console_file
        console = AdaptiveEpisodeConsole(console_file, io)
        println(console, "R-BA-POMCP output directory: ", directory)
        episode = open(log_path, "w") do log_file
            open(reward_csv_path, "w") do reward_io
                logger = DS.EpisodeLogger(console, log_file; details=false)
                RBAPOMCP.simulate_r_ba_pomcp(policy; H, seed, N_f, fault_steps=steps, fault_actions=actions,
                    logger, reward_io)
            end
        end
        DS.save_reward_chart(reward_chart_path, episode.history)
        result = (; episode..., log_path, reward_csv_path, reward_chart_path)
        artifacts = save_adaptive_output(model, result, directory, console; generate_gif, generate_jpgs)
        return (; result..., artifacts..., output_directory=directory)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) != 2 || ARGS[1] != "--config"
        println(stderr, "Usage: julia --project=. examples/run_r_ba_pomcp.jl --config PATH")
        exit(2)
    end
    run_r_ba_pomcp_example(ARGS[2])
end
