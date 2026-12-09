if !isdefined(@__MODULE__, :BARPOMCP)
    include(joinpath(@__DIR__, "..", "src", "BARPOMCP.jl"))
end
using .BARPOMCP
using Printf: @printf
import .DroneSurveillanceAdaptive as DS
if !isdefined(@__MODULE__, :load_adaptive_config)
    include(joinpath(@__DIR__, "adaptive_config.jl"))
end
if !isdefined(@__MODULE__, :save_adaptive_output)
    include(joinpath(@__DIR__, "adaptive_output.jl"))
end

const DEFAULT_BAR_POMCP_CONFIG = normpath(joinpath(@__DIR__, "..", "config", "bar_pomcp.toml"))

function grid_pair(value, name)
    value isa Vector && length(value) == 2 && all(v -> v isa Int, value) ||
        throw(ArgumentError("$name must be a pair of integers"))
    return DS.DSPos(value)
end

function print_bar_pomcp_timings(io, timing)
    println(io, "\nBAR-POMCP component timings (wall-clock)")
    println(io, "Totals include nested work and may overlap. Compilation and profiling overhead are included where incurred.")
    @printf(io, "%-56s %10s %13s %13s\n", "Code block", "Calls", "Total (s)", "Mean (ms)")
    function print_row(label, calls, seconds)
        mean = calls == 0 ? "-" : string(round(1_000 * seconds / calls; digits=6))
        @printf(io, "%-56s %10d %13.6f %13s\n", label, calls, seconds, mean)
    end
    print_row("Episode loop", 1, timing.episode_wall_seconds)
    print_row("Plan real actions", timing.steps, timing.planning_seconds)
    print_row("Advance physical simulator", timing.steps, timing.environment_seconds)
    print_row("Update real belief", timing.steps, timing.belief_update_seconds)
    for entry in timing.components
        print_row(entry.label, entry.calls, entry.wall_seconds)
    end
    flush(io)
end

function run_bar_pomcp_example(path=DEFAULT_BAR_POMCP_CONFIG; io=stdout, profile_components::Bool=false)
    config_path = abspath(path)
    document = TOML.parsefile(config_path)
    check_config_keys(document, ("model", "planning", "filtering", "simulation", "faults", "timing", "output"), "config")
    section(name, keys) = check_config_keys(get(document, name, Dict()), keys, "[$name]")
    plan = section("planning", ("simulations", "simulation_budget_mode", "simulation_time_budget_seconds",
        "lookahead", "seed", "uncertainty", "epsilon", "exploration", "pdf_samples"))
    filtering = section("filtering", ("particles",))
    sim = section("simulation", ("episode_horizon", "seed"))
    faults = section("faults", ("max_faults", "steps", "actions"))
    timing = section("timing", ("profile_components",))
    output = section("output", ("directory", "generate_gif", "generate_jpgs"))
    profile_components = config_value(timing, "profile_components", Bool, profile_components)
    directory = config_value(output, "directory", String, DEFAULT_ADAPTIVE_OUTPUT)
    isempty(strip(directory)) && throw(ArgumentError("output directory must be nonempty"))
    output_root = abspath(dirname(config_path), directory)
    generate_gif = config_value(output, "generate_gif", Bool, true)
    generate_jpgs = config_value(output, "generate_jpgs", Bool, generate_gif)

    model = adaptive_example_model()
    if haskey(document, "model")
        grid = section("model", ("size", "region_A", "region_B", "initial_heading", "obstacles"))
        size = grid_pair(get(grid, "size", [3, 3]), "size")
        start = grid_pair(get(grid, "region_A", [1, 1]), "region_A")
        goal = grid_pair(get(grid, "region_B", [1, size[2]]), "region_B")
        for pos in (start, goal)
            all((1 .<= pos) .& (pos .<= size)) || throw(ArgumentError("start and goal must be inside the grid"))
        end
        obstacles = config_value(grid, "obstacles", Vector, [])
        model = DS.DroneSurveillancePOMDP(; size=Tuple(size), region_A=start, region_B=goal,
            obstacles=DS.DSPos[grid_pair(pos, "obstacle") for pos in obstacles],
            initial_heading=config_value(grid, "initial_heading", Int, 0))
    end
    policy = BARPolicy(model; simulations=config_value(plan, "simulations", Int, 384),
        simulation_budget_mode=Symbol(config_value(plan, "simulation_budget_mode", String, "simulations")),
        simulation_time_budget_seconds=config_value(plan, "simulation_time_budget_seconds", Real, 1.0),
        horizon=config_value(plan, "lookahead", Int, 4), seed=config_value(plan, "seed", Int, 1),
        uncertainty=Symbol(config_value(plan, "uncertainty", String, "cdf")),
        epsilon=config_value(plan, "epsilon", Real, 0.05),
        exploration=config_value(plan, "exploration", Real, sqrt(2)),
        hdr_samples=config_value(plan, "pdf_samples", Int, 512),
        particles=config_value(filtering, "particles", Int, nothing))
    schedule(key) = config_value(faults, key, Vector, nothing)
    steps, actions = schedule("steps"), schedule("actions")
    for entries in (steps, actions)
        isnothing(entries) || all(x -> x isa Int, entries) ||
            throw(ArgumentError("fault steps and actions must contain integers"))
    end
    H = config_value(sim, "episode_horizon", Int, 30)
    seed = config_value(sim, "seed", Int, 42)
    N_f = config_value(faults, "max_faults", Int, 2)
    load_adaptive_renderer(generate_gif, generate_jpgs)
    mkpath(output_root)
    directory = mktempdir(output_root; prefix="bar_pomcp_seed$(seed)_H$(H)_L$(policy.horizon)_", cleanup=false)
    log_path = joinpath(directory, "episode.jsonl")
    reward_csv_path = joinpath(directory, "rewards.csv")
    reward_chart_path = joinpath(directory, "rewards.svg")
    return open(joinpath(directory, "console.log"), "w") do console_file
        console = AdaptiveEpisodeConsole(console_file, io)
        println(console, "BAR-POMCP output directory: ", directory)
        episode = open(log_path, "w") do log_file
            open(reward_csv_path, "w") do reward_io
                logger = DS.EpisodeLogger(console, log_file)
                simulate_bar_pomcp(policy; H, seed, N_f, fault_steps=steps, fault_actions=actions,
                    logger, reward_io, profile_components)
            end
        end
        println(console, "Termination: ", episode.reason, ", steps: ", episode.steps,
            ", total reward: ", episode.total_reward)
        DS.save_reward_chart(reward_chart_path, episode.history)
        result = (; episode..., log_path, reward_csv_path, reward_chart_path)
        artifacts = save_adaptive_output(model, result, directory, console; generate_gif, generate_jpgs)
        if profile_components
            print_bar_pomcp_timings(console, episode.timing)
        end
        return (; result..., artifacts..., output_directory=directory)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if isempty(ARGS)
        run_bar_pomcp_example(; profile_components=true)
    elseif length(ARGS) == 2 && ARGS[1] == "--config"
        run_bar_pomcp_example(ARGS[2]; profile_components=true)
    else
        throw(ArgumentError("usage: julia --project=. examples/run_bar_pomcp.jl [--config PATH]"))
    end
end
