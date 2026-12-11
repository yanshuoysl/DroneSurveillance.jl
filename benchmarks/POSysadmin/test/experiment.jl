include("experiment_io.jl")

warmup_loader(model, settings, config_path) = nothing

function run_trial(model::SysAdminPOMDP; steps::Int=DEFAULT_HORIZON, simulation_seed::Int=42,
                   planner_seed::Int=1, planning=(;), profile_components::Bool=false, log=nothing)
    steps > 0 || throw(ArgumentError("episode length must be positive"))
    simulation_seed >= 0 || throw(ArgumentError("simulation seed must be nonnegative"))
    started = time_ns()
    environment_rng = MersenneTwister(simulation_seed)
    policy = POLICY(model; seed=planner_seed, planning...)
    profile = profile_components ? BARPOMCP.component_timers() : nothing
    updater = POMDPs.updater(policy)
    initial = POMDPs.initialstate(model)
    belief = POMDPs.initialize_belief(updater, initial)
    state = rand(environment_rng, initial)
    write_event(log, :start; model.n, model.topology, simulation_seed, planner_seed,
                discount=POMDPs.discount(model), steps, lookahead=policy.horizon, planner_metadata(policy)...,
                policy.simulations, policy.simulation_budget_mode, policy.simulation_time_budget_seconds)

    total_reward = discounted_reward = 0.0
    simulations_completed = 0
    planning_seconds = environment_seconds = belief_update_seconds = 0.0
    for step in 1:steps
        limit = min(policy.horizon, steps - step + 1)
        before_plan = time_ns()
        decision = trial_search(policy, belief; limit, profile)
        planning_time = seconds_since(before_plan)
        a = decision.action

        before_environment = time_ns()
        (; sp, o, r) = POMDPs.gen(model, state, a, environment_rng)
        environment_time = seconds_since(before_environment)

        before_update = time_ns()
        posterior = trial_update(updater, belief, a, o, profile)
        update_time = seconds_since(before_update)

        total_reward += r
        discounted_reward += POMDPs.discount(model)^(step - 1) * r
        simulations_completed += decision.simulations_completed
        planning_seconds += planning_time
        environment_seconds += environment_time
        belief_update_seconds += update_time

        action_results = [(; action, value=trial_action_value(branch), branch.visits)
                          for (action, branch) in zip(POMDPs.actions(model), decision.root.branches)]
        write_event(log, :step; step, state, action=a, observation=o, next_state=sp,
                    working_machines=count_ones(sp), reward=r, cumulative_reward=total_reward, discounted_reward,
                    decision.lookahead, decision.simulations_completed, action_results,
                    belief_size=length(belief), posterior_size=length(posterior),
                    planning_seconds=planning_time, environment_seconds=environment_time,
                    belief_update_seconds=update_time)
        state, belief = sp, posterior
    end
    timing = (; trial_wall_seconds=seconds_since(started), planning_seconds,
              environment_seconds, belief_update_seconds, planning_seconds_per_step=planning_seconds / steps)
    if profile_components
        timing = (; timing..., components=filter(entry -> entry.calls > 0, BARPOMCP.component_report(profile)))
    end
    result = (; steps, total_reward, discounted_reward, simulations_completed, timing)
    write_event(log, :stop; result...)
    return result
end

function run_experiment(path; io=stdout)
    config_path = abspath(path)
    settings = TOML.parsefile(config_path)
    domain = get(settings, "model", Dict())
    experiment = get(settings, "experiment", Dict())
    plan = get(settings, "planning", Dict())
    timing_settings = get(settings, "timing", Dict())
    model = SysAdminPOMDP(get(domain, "machines", 3), Symbol(get(domain, "topology", "linear"));
                          discount=get(domain, "discount", 0.95))
    steps = get(experiment, "steps", DEFAULT_HORIZON)
    trials = get(experiment, "trials", 1)
    trials isa Int && trials > 0 || throw(ArgumentError("trials must be a positive integer"))
    simulation_seed = get(experiment, "simulation_seed", 42)
    planner_seed = get(plan, "seed", 1)
    for seed in (simulation_seed, planner_seed)
        seed isa Int && 0 <= seed <= typemax(Int) - (trials - 1) ||
            throw(ArgumentError("seeds must be nonnegative integers that fit for all trials"))
    end
    planning = (; horizon=get(plan, "lookahead", DEFAULT_HORIZON), simulations=get(plan, "simulations", 128),
                simulation_budget_mode=Symbol(get(plan, "simulation_budget_mode", "simulations")),
                simulation_time_budget_seconds=get(plan, "simulation_time_budget_seconds", 1.0),
                exploration=get(plan, "exploration", sqrt(2)), extra_planning_options(settings, plan)...)
    load_warmup = warmup_loader(model, settings, config_path)
    profile_components = get(timing_settings, "profile_components", false)
    output_path = get(experiment, "output_directory", "../test/output/$PLANNER_SLUG")
    isempty(strip(output_path)) && throw(ArgumentError("output directory must be nonempty"))
    output_root = abspath(dirname(config_path), output_path)
    mkpath(output_root)
    directory = mktempdir(output_root; prefix="$(PLANNER_SLUG)_batch_", cleanup=false)
    cp(config_path, joinpath(directory, "config.toml"))
    episodes_path = joinpath(directory, "episodes.csv")
    summary_path = joinpath(directory, "summary.csv")
    println(io, "Experiment output directory: ", directory)

    total_reward = total_discounted_reward = planning_seconds = 0.0
    training_seconds = 0.0
    decisions = 0
    training_columns = isnothing(load_warmup) ? "" : ",training_trajectories,training_steps,training_seconds"
    open(episodes_path, "w") do csv
        println(csv, "trial,simulation_seed,planner_seed,steps,total_reward,discounted_reward,",
                "simulations_completed,planning_seconds,belief_update_seconds,trial_wall_seconds,",
                "run_folder,planning_seconds_per_step", training_columns)
        for trial in 1:trials
            sim_seed = simulation_seed + (trial - 1)
            plan_seed = planner_seed + (trial - 1)
            folder = "trial_$(lpad(trial, 4, '0'))"
            trial_directory = mkdir(joinpath(directory, folder))
            warmup = isnothing(load_warmup) ? (; planning=(;), metrics=(;)) : load_warmup(sim_seed)
            trial_planning = merge(planning, warmup.planning)
            result = open(joinpath(trial_directory, "episode.jsonl"), "w") do log
                run_trial(model; steps, simulation_seed=sim_seed, planner_seed=plan_seed,
                          planning=trial_planning, profile_components, log)
            end
            write_json_file(joinpath(trial_directory, "timing.json"), (; result.timing..., warmup.metrics...))
            timing = result.timing
            total_reward += result.total_reward
            total_discounted_reward += result.discounted_reward
            planning_seconds += timing.planning_seconds
            training_seconds += get(warmup.metrics, :training_seconds, 0.0)
            decisions += result.steps
            println(csv, join((trial, sim_seed, plan_seed, result.steps, result.total_reward,
                               result.discounted_reward, result.simulations_completed, timing.planning_seconds,
                               timing.belief_update_seconds, timing.trial_wall_seconds, folder,
                               timing.planning_seconds_per_step, values(warmup.metrics)...), ','))
            flush(csv)
            println(io, "Trial ", trial, "/", trials, " cumulative reward ", result.total_reward,
                    ", discounted reward ", round(result.discounted_reward; digits=3), " with ", result.simulations_completed,
                    " simulations, ", round(timing.planning_seconds_per_step; sigdigits=4), " s per decision")
        end
    end
    open(summary_path, "w") do csv
        training_header = isnothing(load_warmup) ? "" : ",mean_training_seconds"
        training_summary = isnothing(load_warmup) ? () : (training_seconds / trials,)
        println(csv, "trials,mean_total_reward,mean_discounted_reward,mean_planning_seconds,",
                "mean_planning_seconds_per_step", training_header)
        println(csv, join((trials, total_reward / trials, total_discounted_reward / trials,
                           planning_seconds / trials, planning_seconds / decisions, training_summary...), ','))
    end
    println(io, "Saved summary to ", summary_path)
    return (; directory, episodes_path, summary_path)
end

function main(args)
    isempty(args) && return run_experiment(DEFAULT_CONFIG)
    length(args) == 2 && args[1] == "--config" && return run_experiment(args[2])
    throw(ArgumentError("usage: julia --project=. benchmarks/POSysadmin/test/run_$(PLANNER_SLUG).jl [--config PATH]"))
end
