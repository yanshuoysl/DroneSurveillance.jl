struct LUISnapshot
    robust::Array{Float64,3}
    optimistic::Array{Float64,3}
    nominal::Vector{Vector{Float64}}
end

function solve_snapshot(estimator, horizon)
    model = estimator.model
    rows = estimator.rows
    robust = interval_action_values(model, rows, horizon; optimistic=false)
    optimistic = interval_action_values(model, rows, horizon; optimistic=true)
    return LUISnapshot(robust, optimistic, nominal_row.(rows))
end

mutable struct LUILearner
    estimator::LUIEstimator
    horizon::Int
    snapshot::LUISnapshot
    sampling_values::Array{Float64,3}
    policy_seconds::Float64
    epochs::Int
    trajectories::Int
    transitions::Int
    samples::Int
end

function LUILearner(model, horizon::Int)
    estimator = LUIEstimator(model)
    elapsed = @elapsed snapshot = solve_snapshot(estimator, horizon)
    return LUILearner(estimator, horizon, snapshot, snapshot.optimistic, elapsed, 0, 0, 0, 0)
end

# The epoch model is fixed, and the camera depends only on the physical state.
# A forward message and its parent chain therefore represent the exact joint
# posterior implicitly, including the count vector determined by each path.
mutable struct LUIBelief
    model::LUIModel
    nominal::Vector{Vector{Float64}}
    logmass::Vector{Float64}
    previous::Union{Nothing,LUIBelief}
    action::Int
end

function LUIBelief(model, nominal)
    mass = fill(-Inf, length(model.states))
    mass[1] = 0.0
    return LUIBelief(model, nominal, mass, nothing, 0)
end

mutable struct EpisodePolicy{R<:AbstractRNG} <: POMDPs.Policy
    values::Array{Float64,3}
    remaining::Int
    exploring::Bool
    rng::R
    decision::Union{Nothing,NamedTuple}
end

function belief_action_values(belief, values, remaining)
    result = zeros(DS.N_ACTIONS)
    for (state, logmass) in enumerate(belief.logmass)
        isfinite(logmass) || continue
        mass = exp(logmass)
        for a in eachindex(result)
            result[a] += mass * values[a, state, remaining]
        end
    end
    return result
end

function exploration_action(best, n, weight, rng)
    (weight == 1 || rand(rng) < weight) && return best
    other = rand(rng, 1:n-1)
    return other < best ? other : other + 1
end

function POMDPs.action(policy::EpisodePolicy, belief::LUIBelief)
    values = belief_action_values(belief, policy.values, policy.remaining)
    best = argmax(values)
    a = policy.exploring ?
        exploration_action(best, length(values), belief.model.options.exploration_weight, policy.rng) : best
    action_results = [(; action, value) for (action, value) in enumerate(values)]
    policy.decision = (; stage=policy.remaining, value=values[a], selection_gap=nothing, action_results)
    policy.remaining -= 1
    return a
end

function DS.episode_planning_record(policy::EpisodePolicy, steps)
    return (; decision=policy.decision, episode_stage=steps, lookahead=nothing,
        mode=policy.exploring ? :lui_optimistic : :lui_pessimistic, fit=nothing)
end

struct LUIUpdater <: POMDPs.Updater end

function POMDPs.update(::LUIUpdater, belief::LUIBelief, a::Int, o)
    model = belief.model
    pomdp = model.pomdp
    DS.obsindex(pomdp, o)
    a in actions(pomdp) || throw(ArgumentError("invalid drone action"))
    masses = fill(-Inf, length(model.states))
    for (state, prior) in enumerate(belief.logmass)
        isfinite(prior) || continue
        i = row_index(state, a)
        for (j, destination) in enumerate(model.destinations[i])
            p = belief.nominal[i][j]
            p > 0 || continue
            masses[destination] = DS.belief_logadd(masses[destination], prior + log(p))
        end
    end
    likelihoods = Dict{Tuple{DS.DSState,DS.AdaptiveOutcome},Float64}()
    evidence = -Inf
    for (destination, mass) in enumerate(masses)
        isfinite(mass) || continue
        s = model.states[destination]
        likelihood = get!(likelihoods, (s.config, s.outcome)) do
            DS.belief_camera_loglikelihood(pomdp, s.config, s.outcome, o)
        end
        masses[destination] = mass + likelihood
        evidence = DS.belief_logadd(evidence, masses[destination])
    end
    isfinite(evidence) || throw(DS.ZeroObservationEvidence(a, o))
    masses .-= evidence
    return LUIBelief(model, belief.nominal, masses, belief, a)
end

function draw_log_index(rng, logmass)
    weights = exp.(logmass .- maximum(logmass))
    return rand(rng, Categorical(weights ./ sum(weights)))
end

"""Draw (pose, mode, counts) by tracing one exact posterior path backwards."""
function sample_hyperstate(belief::LUIBelief, rng)
    model = belief.model
    destination = draw_log_index(rng, belief.logmass)
    final = model.states[destination]
    increments = Dict{DS.CountKey,Int}()
    weights = similar(belief.logmass)
    frame = belief
    while frame.previous !== nothing
        previous = frame.previous
        a = frame.action
        fill!(weights, -Inf)
        for (state, mass) in enumerate(previous.logmass)
            isfinite(mass) || continue
            i = row_index(state, a)
            j = findfirst(==(destination), model.destinations[i])
            j === nothing && continue
            weights[state] = mass + log(belief.nominal[i][j])
        end
        state = draw_log_index(rng, weights)
        s, sp = model.states[state], model.states[destination]
        if !DS.is_terminal(s)
            key = DS.CountKey(s.config, s.mode, a, sp.config, sp.mode)
            increments[key] = get(increments, key, 0) + 1
        end
        destination = state
        frame = previous
    end
    return DS.adaptive_state(model.pomdp, final.config, final.mode, DS.DirichletCounts(increments))
end

function DS.belief_record(logger, b::LUIBelief; pomdp=nothing)
    positions = Dict{Tuple{DS.DSState,DS.AdaptiveOutcome},Float64}()
    modes = Dict{DS.FaultMode,Float64}()
    for (id, mass) in enumerate(b.logmass)
        isfinite(mass) || continue
        s = b.model.states[id]
        position = (s.config, s.outcome)
        positions[position] = DS.belief_logadd(get(positions, position, -Inf), mass)
        modes[s.mode] = DS.belief_logadd(get(modes, s.mode, -Inf), mass)
    end
    pose_order(item) = (Tuple(first(item)[1].quad)..., first(item)[1].heading, Int(first(item)[2]))
    configurations = [ (; position=Tuple(s.quad), s.heading, outcome=string(outcome),
        probability=exp(w), log_probability=w, available_actions=pomdp === nothing ? nothing : actions(pomdp, s))
        for ((s, outcome), w) in sort!(collect(positions); by=pose_order)]
    mode_records = [(; mode, probability=exp(w), log_probability=w)
        for (mode, w) in sort!(collect(modes); by=item -> DS.mode_index(first(item)))]
    return (; size=count(isfinite, b.logmass), configurations, modes=mode_records,
        representation=:implicit_hyperstate_posterior)
end

function DS.log_decision!(logger, pomdp, b::LUIBelief, a, decision, step;
        episode_stage=nothing, lookahead=nothing, planning_mode=nothing, fit=nothing)
    logger === nothing && return
    prior = DS.belief_record(logger, b; pomdp)
    candidates = decision.action_results
    DS.episode_event(logger, :decision; step, decision.stage, episode_stage, planning_mode,
        action=a, candidates, prior, available_actions=actions(pomdp),
        boundary_risks=DS.boundary_action_diagnostics(pomdp, prior))
    if logger.terminal !== nothing
        println(logger.terminal, "Step ", step, ": action=", a, " (", DS.action_name(a), ")",
            ", steps remaining=", decision.stage, ", action values=", [round(c.value; digits=6) for c in candidates])
    end
end

function DS.log_posterior!(logger, pomdp, b::LUIBelief, bp, a, o, decision, step; filter_report=nothing)
    logger === nothing && return
    posterior = DS.belief_record(logger, bp; pomdp)
    DS.episode_event(logger, :belief_update; step, posterior)
    if logger.terminal !== nothing
        println(logger.terminal, "  exact posterior over ", posterior.size, " physical states")
    end
end

"""
    simulate_lui(learner; seed, planner_seed, exploring=false, ...)

Run one camera-only trajectory under the learner's finite-horizon objective.
By default execute the pessimistic policy without changing the learner.
"""
function simulate_lui(learner::LUILearner; seed::Integer=42,
        planner_seed::Integer=1, exploring::Bool=false,
        fault_steps=nothing, fault_actions=nothing, logger=nothing, reward_io=nothing)
    H = learner.horizon
    model = learner.estimator.model
    state = first(model.states)
    master = MersenneTwister(seed)
    schedule_rng, fault_rng, observation_rng = (MersenneTwister(rand(master, UInt)) for _ in 1:3)
    env = DS.HiddenFaultEnvironment(H, model.max_faults; fault_steps, fault_actions, schedule_rng, fault_rng)
    snapshot = learner.snapshot
    values = exploring ? learner.sampling_values : snapshot.robust
    policy = EpisodePolicy(values, H, exploring, MersenneTwister(planner_seed), nothing)
    belief = LUIBelief(model, snapshot.nominal)
    options = model.options
    DS.episode_event(logger, :configuration; seed, planner_seed, episode_horizon=H,
        training_trajectories=learner.trajectories,
        learning_epochs=learner.epochs, exploring, uncertainty=:lui, options.semantics,
        options.epsilon, options.strength, options.strength_cap, options.exploration_weight,
        filtering=:exact_implicit_hyperstate, model.max_faults, map=DS.episode_map_record(model.pomdp),
        rewards=(; collision=-1.0, ordinary=0.0, goal=1.0))
    episode = DS.simulate_adaptive(model.pomdp, policy, LUIUpdater(), belief;
        H, environment=env, initial_state=state, rng=observation_rng, logger, reward_io,
        planner_name="LUI-POMDP")
    return (; episode..., fault_steps=env.fault_steps)
end

function checkpoint(learner)
    start_value(q) = learner.horizon == 0 ? 0.0 : maximum(@view q[:, 1, end])
    return (; epoch=learner.epochs, trajectories=learner.trajectories, transitions=learner.transitions,
        uncertain_samples=learner.samples, learned_rows=length(learner.estimator.accumulated),
        policy_seconds=learner.policy_seconds, mdp_robust_value=start_value(learner.snapshot.robust),
        mdp_optimistic_value=start_value(learner.snapshot.optimistic))
end

"""
    learn!(learner; trajectories, seed, planner_seed, on_checkpoint, on_trajectory, ...)

Collect complete optimistic trajectories, commit at doubling epochs, and flush
the last batch. Callbacks receive metrics and the current learner at checkpoints.
Only sampled camera posterior counts feed the estimator.
"""
function learn!(learner::LUILearner; trajectories::Int, seed::Integer=100_042,
        planner_seed::Integer=1, on_checkpoint=(_, _) -> nothing, on_trajectory=_ -> nothing,
        simulation...)
    trajectories >= 0 || throw(ArgumentError("training trajectories must be nonnegative"))
    sim_rng = MersenneTwister(seed)
    policy_rng = MersenneTwister(planner_seed)
    on_checkpoint(checkpoint(learner), learner)
    for k in 1:trajectories
        episode_seed, action_seed = rand(sim_rng, UInt), rand(policy_rng, UInt)
        episode = simulate_lui(learner; simulation..., seed=episode_seed, planner_seed=action_seed,
            exploring=true)
        collect_trajectory!(learner.estimator, sample_hyperstate(episode.final_belief, policy_rng).counts)
        learner.trajectories += 1
        learner.transitions += episode.steps
        on_trajectory((; trajectory=learner.trajectories, simulation_seed=episode_seed,
            planner_seed=action_seed, episode.reason, episode.steps, episode.total_reward))
        if epoch_ready(learner.estimator) || k == trajectories
            learner.samples += commit_epoch!(learner.estimator)
            reference = learner.estimator.model.options.semantics == :reference
            # Java builds the next explorer before getCurrentResults updates its model.
            previous_optimistic = learner.snapshot.optimistic
            learner.policy_seconds = @elapsed learner.snapshot =
                solve_snapshot(learner.estimator, learner.horizon)
            learner.sampling_values = reference ? previous_optimistic : learner.snapshot.optimistic
            learner.epochs += 1
            on_checkpoint(checkpoint(learner), learner)
        end
    end
    return learner
end
