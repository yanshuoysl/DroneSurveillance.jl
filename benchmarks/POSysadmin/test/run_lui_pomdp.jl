module POSysadminLUIExperiment

using Random: MersenneTwister, rand
using TOML
import POMDPs

include(joinpath(@__DIR__, "..", "..", "..", "src", "LUIPOMDP.jl"))
using .DroneSurveillanceAdaptive: episode_json
include(joinpath(@__DIR__, "..", "src", "POSysadmin.jl"))
include(joinpath(@__DIR__, "..", "src", "lui_pomdp.jl"))
using .POSysadmin
using .POSysadminLUIPOMDP
include("experiment_io.jl")

const DEFAULT_CONFIG = joinpath(@__DIR__, "..", "config", "lui_pomdp.toml")

function run_trial(learner; steps::Int, simulation_seed::Integer, planner_seed=nothing,
                   exploration_rng=nothing, log=nothing)
    started = time_ns()
    model = learner.estimator.model.pomdp
    discount = POMDPs.discount(model)
    environment_rng = MersenneTwister(simulation_seed)
    updater = lui_updater(learner)
    initial = POMDPs.initialstate(model)
    belief = POMDPs.initialize_belief(updater, initial)
    state = rand(environment_rng, initial)
    exploring = exploration_rng !== nothing
    beliefs = Vector{Float64}[]
    actions = Int[]
    observations = Int[]
    exploring && push!(beliefs, belief)
    write_event(log, :start; model.n, model.topology, simulation_seed, planner_seed, discount, steps,
                lookahead=learner.horizon, planner="LUI-POMDP", learner.epochs, learner.trajectories,
                learner.estimator.model.options.semantics)

    total_reward = discounted_reward = 0.0
    planning_seconds = environment_seconds = belief_update_seconds = 0.0
    for step in 1:steps
        lookahead = min(learner.horizon, steps - step + 1)
        planning_time = @elapsed decision = lui_decision(learner, belief; limit=lookahead, exploration_rng)
        a = decision.action
        environment_time = @elapsed (; sp, o, r) = POMDPs.gen(model, state, a, environment_rng)
        update_time = @elapsed posterior = POMDPs.update(updater, belief, a, o)
        if exploring
            push!(actions, a)
            push!(observations, o)
            push!(beliefs, posterior)
        end

        total_reward += r
        discounted_reward += discount^(step - 1) * r
        planning_seconds += planning_time
        environment_seconds += environment_time
        belief_update_seconds += update_time
        write_event(log, :step; step, state, action=a, observation=o, next_state=sp,
                    working_machines=count_ones(sp), reward=r, cumulative_reward=total_reward, discounted_reward,
                    lookahead, decision.action_results, belief_size=count(!iszero, belief),
                    posterior_size=count(!iszero, posterior), planning_seconds=planning_time,
                    environment_seconds=environment_time, belief_update_seconds=update_time)
        state, belief = sp, posterior
    end
    timing = (; trial_wall_seconds=seconds_since(started), planning_seconds, environment_seconds,
              belief_update_seconds, planning_seconds_per_step=planning_seconds / steps)
    result = (; steps, total_reward, discounted_reward, timing)
    write_event(log, :stop; result...)
    return (; result..., beliefs, actions, observations)
end

function learning_settings(settings)
    learning = get(settings, "learning", Dict())
    learning isa AbstractDict || throw(ArgumentError("[learning] must be a TOML table"))
    trajectories = get(learning, "trajectories", 20)
    trajectories isa Int && trajectories >= 0 ||
        throw(ArgumentError("[learning].trajectories must be a nonnegative integer"))
    options = LUIOptions(; semantics=Symbol(get(learning, "semantics", "paper")),
        epsilon=get(learning, "epsilon", 1e-4), strength=Tuple(get(learning, "prior_strength", [5, 10])),
        strength_cap=Tuple(get(learning, "strength_cap", [20, 30])),
        exploration_weight=get(learning, "exploration_weight", 0.8))
    return (; trajectories, options, seed=get(learning, "seed", 100_042),
            planner_seed=get(learning, "planner_seed", 100_001))
end

function save_intervals(path, estimator)
    (; pomdp, options, destinations) = estimator.model
    states, actions = POMDPs.states(pomdp), POMDPs.actions(pomdp)
    learned_rows = map(sort!(collect(keys(estimator.visits)); by=key -> reverse(Tuple(key)))) do key
        ai, si = Tuple(key)
        row = estimator.rows[key]
        return (; state=states[si], action=actions[ai], visits=estimator.visits[key],
                successors=states[destinations[key]], row.lower, row.upper, row.strength,
                nominal=estimator.nominal[key])
    end
    (; semantics, epsilon, strength, strength_cap, exploration_weight) = options
    write_json_file(path, (; semantics, epsilon, strength, strength_cap, exploration_weight, learned_rows))
end

function train_trial!(learner, directory, learning; steps, simulation_seed, planner_seed)
    evaluation = nothing
    checkpoint_evaluation_seconds = 0.0
    graph = learner.estimator.model
    available_rows = count(row -> length(row) > 1, graph.destinations)
    initial = POMDPs.mode(POMDPs.initialstate(graph.pomdp))
    si = POMDPs.stateindex(graph.pomdp, initial)
    h = min(steps, learner.horizon)
    open(joinpath(directory, "training_trajectories.csv"), "w") do training
        println(training, "trajectory,simulation_seed,exploration_seed,steps,total_reward,discounted_reward,training_seconds")
        open(joinpath(directory, "learning_curve.csv"), "w") do curve
            println(curve, "epoch,training_trajectories,uncertain_samples,learned_rows,available_rows,",
                    "training_seconds,epoch_solve_seconds,mdp_robust_value,mdp_optimistic_value,",
                    "total_reward,discounted_reward,evaluation_seconds")
            function on_checkpoint(current)
                evaluation = open(joinpath(directory, "episode.jsonl"), "w") do log
                    run_trial(current; steps, simulation_seed, planner_seed, log)
                end
                evaluation_seconds = evaluation.timing.trial_wall_seconds
                checkpoint_evaluation_seconds += evaluation_seconds
                estimator = current.estimator
                println(curve, join((current.epochs, current.trajectories, sum(values(estimator.visits); init=0),
                    length(estimator.visits), available_rows,
                    current.training_seconds, current.epoch_solve_seconds,
                    maximum(@view current.robust[:, si, h]), maximum(@view current.optimistic[:, si, h]),
                    evaluation.total_reward, evaluation.discounted_reward, evaluation_seconds), ','))
                flush(curve)
            end
            on_trajectory(entry) = println(training, join(Tuple(entry), ','))
            open(joinpath(directory, "warmup.csv"), "w") do warmup
                println(warmup, WARMUP_HEADER)
                learn!(learner; learning.trajectories, learning.seed, planner_seed=learning.planner_seed,
                       on_checkpoint, on_trajectory) do current, seed, rng
                    episode = run_trial(current; steps, simulation_seed=seed, exploration_rng=rng)
                    trajectory = current.trajectories + 1
                    for (step, (a, o)) in enumerate(zip(episode.actions, episode.observations))
                        println(warmup, join((simulation_seed, trajectory, step, a, o), ','))
                    end
                    return episode
                end
            end
        end
    end
    save_intervals(joinpath(directory, "learned_intervals.json"), learner.estimator)
    return evaluation, checkpoint_evaluation_seconds
end

function run_lui_pomdp_experiment(path=DEFAULT_CONFIG; io=stdout)
    config_path = abspath(path)
    settings = TOML.parsefile(config_path)
    domain = get(settings, "model", Dict())
    experiment = get(settings, "experiment", Dict())
    plan = get(settings, "planning", Dict())
    learning = learning_settings(settings)
    trials, steps = get(experiment, "trials", 1), get(experiment, "steps", DEFAULT_HORIZON)
    lookahead = get(plan, "lookahead", DEFAULT_HORIZON)
    for (name, value) in (("trials", trials), ("steps", steps), ("lookahead", lookahead))
        value isa Int && value > 0 || throw(ArgumentError("$name must be a positive integer"))
    end
    simulation_seed, planner_seed = get(experiment, "simulation_seed", 42), get(plan, "seed", 1)
    for seed in (simulation_seed, planner_seed, learning.seed, learning.planner_seed)
        seed isa Int && 0 <= seed <= typemax(Int) - (trials - 1) ||
            throw(ArgumentError("seeds must be nonnegative integers that fit for all trials"))
    end
    output_path = get(experiment, "output_directory", "../test/output/lui_pomdp")
    output_path isa String && !isempty(strip(output_path)) ||
        throw(ArgumentError("output directory must be a nonempty path"))
    model = SysAdminPOMDP(get(domain, "machines", 3), Symbol(get(domain, "topology", "linear"));
                          discount=get(domain, "discount", 0.95))
    model_setup_seconds = @elapsed graph = SysAdminLUIModel(model; learning.options)
    output_root = abspath(dirname(config_path), output_path)
    mkpath(output_root)
    directory = mktempdir(output_root; prefix="lui_pomdp_batch_", cleanup=false)
    cp(config_path, joinpath(directory, "config.toml"))
    episodes_path, summary_path = joinpath.(directory, ("episodes.csv", "summary.csv"))
    println(io, "Experiment output directory: ", directory)

    total_reward = total_discounted_reward = planning_seconds = training_seconds = 0.0
    initial_solve_seconds = epoch_solve_seconds = 0.0
    open(episodes_path, "w") do csv
        println(csv, "trial,simulation_seed,planner_seed,steps,total_reward,discounted_reward,",
                "planning_seconds,belief_update_seconds,trial_wall_seconds,run_folder,planning_seconds_per_step,",
                "training_trajectories,training_steps,learned_rows,training_seconds,initial_solve_seconds,epoch_solve_seconds")
        for trial in 1:trials
            offset = trial - 1
            sim_seed, plan_seed = simulation_seed + offset, planner_seed + offset
            trial_learning = merge(learning, (; seed=learning.seed + offset, planner_seed=learning.planner_seed + offset))
            folder = "trial_$(lpad(trial, 4, '0'))"
            trial_directory = mkdir(joinpath(directory, folder))
            learner = SysAdminLUILearner(graph; horizon=min(lookahead, steps))
            result, checkpoint_evaluation_seconds = train_trial!(learner, trial_directory, trial_learning;
                steps, simulation_seed=sim_seed, planner_seed=plan_seed)
            (; timing) = result
            write_json_file(joinpath(trial_directory, "timing.json"), (; timing...,
                learner.training_seconds, learner.initial_solve_seconds, learner.epoch_solve_seconds,
                checkpoint_evaluation_seconds))
            total_reward += result.total_reward
            total_discounted_reward += result.discounted_reward
            planning_seconds += timing.planning_seconds
            training_seconds += learner.training_seconds
            initial_solve_seconds += learner.initial_solve_seconds
            epoch_solve_seconds += learner.epoch_solve_seconds
            println(csv, join((trial, sim_seed, plan_seed, result.steps, result.total_reward,
                result.discounted_reward, timing.planning_seconds, timing.belief_update_seconds,
                timing.trial_wall_seconds, folder, timing.planning_seconds_per_step, learner.trajectories,
                steps * learner.trajectories, length(learner.estimator.visits), learner.training_seconds,
                learner.initial_solve_seconds, learner.epoch_solve_seconds), ','))
            flush(csv)
            println(io, "Trial $trial/$trials discounted reward $(round(result.discounted_reward; digits=3)) after $(learner.trajectories) training episodes")
        end
    end
    open(summary_path, "w") do csv
        println(csv, "trials,mean_total_reward,mean_discounted_reward,mean_planning_seconds,",
                "mean_planning_seconds_per_step,mean_training_seconds,mean_initial_solve_seconds,",
                "mean_epoch_solve_seconds,model_setup_seconds")
        println(csv, join((trials, total_reward / trials, total_discounted_reward / trials,
            planning_seconds / trials, planning_seconds / (trials * steps), training_seconds / trials,
            initial_solve_seconds / trials, epoch_solve_seconds / trials, model_setup_seconds), ','))
    end
    println(io, "Saved summary to ", summary_path)
    return (; directory, episodes_path, summary_path)
end

function main(args)
    isempty(args) && return run_lui_pomdp_experiment()
    length(args) == 2 && args[1] == "--config" && return run_lui_pomdp_experiment(args[2])
    throw(ArgumentError("usage: julia --project=. benchmarks/POSysadmin/test/run_lui_pomdp.jl [--config PATH]"))
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    POSysadminLUIExperiment.main(ARGS)
end
