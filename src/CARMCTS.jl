if !isdefined(@__MODULE__, :DroneSurveillanceAdaptive)
    include("DroneSurveillanceAdaptive.jl")
end

module CARMCTS

import ..DroneSurveillanceAdaptive as DS
import POMDPs
using Random

export CARPolicy, search, simulate_car_mcts

"""Appendix B. Minimize an expectation in a support-preserving TV ball.
The cheapest positive-support atom can receive all the mass transferred from
more expensive atoms. The TV radius is half the L1 distance.
"""
function tv_minimum(p, values, radius, supported=p .> 0)
    order = sort!(findall(supported); by=i -> values[i])
    cheapest = values[first(order)]
    remaining = radius
    # Accumulate the final masses directly to avoid subtracting large,
    # nearly equal objective values. Mass at equal minima need not move.
    result = 0.0
    transferred = 0.0
    for i in Iterators.reverse(order)
        amount = values[i] > cheapest ? min(p[i], remaining) : 0.0
        result += (p[i] - amount) * values[i]
        transferred += amount
        remaining -= amount
    end
    return result + transferred * cheapest
end

# An observation is the observable successor label for a fixed belief/action.
# Its conditional distribution over complete hyperstates is fixed under the
# nominal drone model. Nature perturbs only the probabilities of these labels.
struct Prediction{B}
    prior::B                              # predicted belief before observing
    probabilities::Vector{Float64}        # complete nominal observation row
    supported::BitVector                  # mathematical support, even after underflow
end

function nominal_row(model, config, mode, action)
    # Fix the nominal transition at the simulator's symmetric Dirichlet prior.
    successors = DS.feasible_successors(model, config, mode, action)
    return (; successors, probability=1.0 / length(successors))
end

function predict(model, belief, action)
    masses = Dict{DS.BeliefHyperstate,Float64}()
    for (parent, logweight) in belief._logprobs
        row = nominal_row(model, parent.config, parent.mode, action)
        mass = logweight + log(row.probability)
        for (config, mode) in row.successors
            outcome = DS.adaptive_state(model, config).outcome
            key = DS.BeliefHyperstate(config, mode, parent.increments, outcome)
            masses[key] = DS.belief_logadd(get(masses, key, -Inf), mass)
        end
    end
    prior = DS.ExactAdaptiveBelief(masses, Val(:logmass))
    # Camera likelihoods depend on configuration alone. Sum over modes and
    # count histories before computing the small, finite observation row.
    by_config = Dict{DS.DSState,Float64}()
    for (key, logmass) in prior._logprobs
        by_config[key.config] = DS.belief_logadd(get(by_config, key.config, -Inf), logmass)
    end
    observations = POMDPs.observations(model)
    logprobs = fill(-Inf, length(observations))
    for (config, logmass) in by_config
        outcome = DS.adaptive_state(model, config).outcome
        for (i, o) in enumerate(observations)
            ll = DS.belief_camera_loglikelihood(model, config, outcome, o)
            ll == -Inf && continue
            logprobs[i] = DS.belief_logadd(logprobs[i], logmass + ll)
        end
    end
    probabilities = exp.(logprobs)
    # Even tiny positive nominal atoms can receive mass from the TV adversary.
    # A structural zero and a floating-point underflow cannot be interchanged.
    probabilities ./= sum(probabilities)
    return Prediction(prior, probabilities, isfinite.(logprobs))
end

function condition(model, prediction, action, o; particles=nothing)
    masses = Dict{DS.BeliefHyperstate,Float64}()
    likelihoods = Dict{DS.DSState,Float64}()
    for (key, logmass) in prediction.prior._logprobs
        ll = get!(likelihoods, key.config) do
            DS.belief_camera_loglikelihood(model, key.config, key.outcome, o)
        end
        ll == -Inf || (masses[key] = logmass + ll)
    end
    isempty(masses) && throw(DS.ZeroObservationEvidence(action, o))
    retained = particles === nothing ? masses : DS.most_probable_masses(masses, particles)
    return DS.ExactAdaptiveBelief(retained, Val(:logmass))
end

# Convert the simulator's transition reward to the paper's fixed r(b,a).
# Only executing a command into a terminal configuration earns a reward.
function stage_rewards(model, belief)
    rewards = zeros(DS.N_ACTIONS)
    entry_rewards = Dict{Tuple{DS.DSState,Int},Float64}()
    for (s, weight) in belief
        DS.is_terminal(s) && continue
        for a in eachindex(rewards)
            entry = get!(entry_rewards, (s.config, a)) do
                dest = DS.adaptive_state(model, DS.commanded_config(s.config, a), s.mode)
                DS.adaptive_reward(model, s, a, dest)
            end
            iszero(entry) && continue
            row = nominal_row(model, s.config, s.mode, a)
            execute_prob = count(dst -> first(dst) != s.config, row.successors) * row.probability
            rewards[a] += weight * execute_prob * entry
        end
    end
    return rewards
end

mutable struct ActionBounds
    projected::Float64
    lower::Float64
    upper::Float64
    pruned::Bool
end

struct Node{B}
    belief::B
    remaining::Int
    rewards::Vector{Float64}
    continuation_lower::Float64
    continuation_upper::Float64
    bounds::Vector{ActionBounds}
    predictions::Vector{Union{Nothing,Prediction{B}}}
    children::Vector{Dict{Int,Node{B}}}
end

function Node(model, belief, remaining)
    return Node(belief, remaining, stage_rewards(model, belief), 1-remaining, remaining-1, 1.0)
end

function Node(belief::B, remaining, rewards, lower, upper, discount) where B
    bounds = [ActionBounds(r, r + discount*lower, r + discount*upper, false) for r in rewards]
    predictions = Vector{Union{Nothing,Prediction{B}}}(nothing, length(rewards))
    return Node{B}(belief, remaining, rewards, lower, upper, bounds, predictions,
                   [Dict{Int,Node{B}}() for _ in rewards])
end

function maximum_bound(node, field)
    return maximum(getproperty(b, field) for b in node.bounds if !b.pruned)
end

function best_action(node, field, rng)
    best = maximum_bound(node, field)
    # Beliefs with equivalent weights can sum in different orders. Break
    # numerical ties during exploration without changing the projected argmax.
    threshold = field === :upper ? best - 8eps(max(1.0, abs(best))) : best
    return rand(rng, findall(b -> !b.pruned && getproperty(b, field) >= threshold, node.bounds))
end

function certify(node)
    a = argmax([b.lower for b in node.bounds])
    return all(i -> i == a || node.bounds[i].upper < node.bounds[a].lower,
               eachindex(node.bounds)), a
end

function backup!(node, a, radius, discount=1.0)
    prediction = node.predictions[a]
    row = prediction.probabilities
    children = node.children[a]
    indices = sort!(collect(keys(children)))
    p = row[indices]
    # Sum the actually missing entries. In particular, a fully explored row
    # has exactly zero outside mass, so TV cannot move mass to a phantom state.
    outside = sum((row[i] for i in eachindex(row) if !haskey(children, i)); init=0.0)
    push!(p, outside)
    supported = trues(length(p))
    supported[end] = length(indices) < count(prediction.supported)
    bounds = node.bounds[a]
    for (field, missing_value) in ((:projected, 0.0), (:lower, node.continuation_lower),
                                  (:upper, node.continuation_upper))
        values = [maximum_bound(children[i], field) for i in indices]
        push!(values, missing_value)
        setproperty!(bounds, field, node.rewards[a] + discount*tv_minimum(p, values, radius, supported))
    end
    best_lower = maximum_bound(node, :lower)
    for b in node.bounds
        b.upper < best_lower && (b.pruned = true)
    end
end

struct CARUpdater <: POMDPs.Updater
    model::DS.DroneSurveillancePOMDP
    particles::Union{Nothing,Int}
    rng::MersenneTwister
end

function POMDPs.update(filter::CARUpdater, b::DS.ExactAdaptiveBelief, a, o)
    bp = condition(filter.model, predict(filter.model, b, a), a, o)
    isnothing(filter.particles) && return bp
    return DS.configuration_stratified_particles(bp, filter.particles; rng=filter.rng).belief
end

struct CARPolicy <: POMDPs.Policy
    model::DS.DroneSurveillancePOMDP
    horizon::Int
    budget::Int
    radius::Float64
    planning_particles::Union{Nothing,Int}
    seed::Int
    rng::MersenneTwister
    filter::CARUpdater
end

"""CAR-MCTS on the observation-history belief MDP. Budget counts nominal successor
draws, including revisits. The nominal drone transition is fixed at the
symmetric Dirichlet prior. Camera observations update belief weights, with
count snapshots carried through as-is. Each belief/action has a fixed,
support-preserving TV ball centered on its nominal observation distribution.
If set, `planning_particles` keeps the K most probable complete
hyperstates after each hypothetical observation, using the BA-POMDP
truncation rule. `particles` controls the real filter between decisions.
Bounds and certificates apply to the supplied root belief and the chosen
planning model, including any hypothetical posterior truncation.
"""
function CARPolicy(model; horizon::Int=2, budget::Int=80, radius::Real=0.1,
                   seed::Int=1, particles::Union{Nothing,Int}=nothing,
                   planning_particles::Union{Nothing,Int}=nothing)
    horizon >= 1 && budget >= 0 || throw(ArgumentError("require horizon >= 1 and budget >= 0"))
    0 <= radius <= 1 || throw(ArgumentError("TV radius must lie in [0,1]"))
    isnothing(particles) || particles > 0 || throw(ArgumentError("particles must be positive"))
    isnothing(planning_particles) || planning_particles > 0 ||
        throw(ArgumentError("planning_particles must be positive"))
    rng = MersenneTwister(seed)
    filter = CARUpdater(model, particles, MersenneTwister(rand(rng, UInt)))
    return CARPolicy(model, horizon, budget, Float64(radius), planning_particles, seed, rng, filter)
end

function decision(root, actions, a, certified, samples, certificate_model)
    bounds = [(; action, b.projected, b.lower, b.upper, b.pruned)
              for (action, b) in zip(actions, root.bounds)]
    return (; action=actions[a], certified, certificate_model, samples, lower=bounds[a].lower, upper=bounds[a].upper,
            projected=bounds[a].projected, bounds)
end

"""Algorithm 1. Return the selected action, its certificate, all root action
bounds, and the number of nominal transitions drawn. Horizon one with tied
actions has no transitions to draw and returns the ordinary uncertified tie.
"""
function search(policy::CARPolicy, belief::DS.ExactAdaptiveBelief; horizon=policy.horizon)
    1 <= horizon <= policy.horizon || throw(ArgumentError("invalid lookahead"))
    model = policy.model
    isempty(POMDPs.actions(model, belief)) && throw(ArgumentError("terminal belief has no decision"))
    root = Node(model, belief, horizon)
    certificate_model = isnothing(policy.planning_particles) ? :exact_belief_mdp : :top_k_belief_mdp
    return search_tree(policy, root, 1:DS.N_ACTIONS, certificate_model)
end

successor_prediction(policy::CARPolicy, belief, a) = predict(policy.model, belief, a)

function successor_node(policy::CARPolicy, prediction, a, i, remaining)
    o = POMDPs.observations(policy.model)[i]
    belief = condition(policy.model, prediction, a, o; particles=policy.planning_particles)
    return Node(policy.model, belief, remaining)
end

function search_tree(policy, root, actions, certificate_model; discount=1.0,
                     budget=policy.budget, within_time=() -> true, certify_on_exit=false)
    samples = 0
    expired = false
    path = Tuple{typeof(root),Int}[]
    while samples < budget && !expired
        certified, a = certify(root)
        certified && return decision(root, actions, a, true, samples, certificate_model)
        root.remaining == 1 && break
        node = root
        empty!(path)
        while node.remaining > 1 && samples < budget
            if !within_time()
                expired = true
                break
            end
            a = best_action(node, :upper, policy.rng)
            prediction = node.predictions[a]
            if isnothing(prediction)
                prediction = successor_prediction(policy, node.belief, actions[a])
                node.predictions[a] = prediction
            end
            i = rand(policy.rng, DS.Distributions.Categorical(prediction.probabilities))
            samples += 1
            push!(path, (node, a))
            remaining = node.remaining - 1
            node = get!(node.children[a], i) do
                successor_node(policy, prediction, actions[a], i, remaining)
            end
        end
        for (parent, a) in Iterators.reverse(path)
            backup!(parent, a, policy.radius, discount)
        end
    end
    # The drone runner follows Algorithm 1's projected return at draw exhaustion.
    # The collision runner also checks the last backup, including a timed partial path.
    if certify_on_exit
        certified, a = certify(root)
        certified && return decision(root, actions, a, true, samples, certificate_model)
    end
    return decision(root, actions, best_action(root, :projected, policy.rng), false, samples, certificate_model)
end

POMDPs.action(p::CARPolicy, b::DS.ExactAdaptiveBelief) = search(p, b).action
POMDPs.updater(p::CARPolicy) = p.filter

mutable struct EpisodePolicy{F} <: POMDPs.Policy
    policy::CARPolicy
    remaining::Int
    decisions::Vector{NamedTuple}
    on_decision::F
end

struct EpisodeDecision{A}
    stage::Int
    value::Float64
    selection_gap::Nothing
    action_results::A
    certified::Bool
    certificate_model::Symbol
    samples::Int
end

function POMDPs.action(p::EpisodePolicy, b::DS.ExactAdaptiveBelief)
    horizon = min(p.remaining, p.policy.horizon)
    result = search(p.policy, b; horizon)
    push!(p.decisions, (; horizon, result...))
    p.remaining -= 1
    return result.action
end

function DS.episode_planning_record(p::EpisodePolicy, steps)
    result = last(p.decisions)
    p.on_decision === nothing || p.on_decision(steps + 1, result)
    candidates = [(; b.action, value=b.projected, lower_bound=b.lower, upper_bound=b.upper, b.pruned)
                  for b in result.bounds]
    decision = EpisodeDecision(0, result.projected, nothing, candidates,
                               result.certified, result.certificate_model, result.samples)
    return (; decision, episode_stage=steps, lookahead=result.horizon, mode=:car_mcts, fit=nothing)
end

function DS.log_decision!(logger, model, belief, a, decision::EpisodeDecision, step;
                          episode_stage=nothing, lookahead=nothing, planning_mode=nothing, fit=nothing)
    logger === nothing && return
    prior = DS.belief_record(logger, belief; pomdp=model)
    available_actions = POMDPs.actions(model, belief)
    boundary_risks = DS.boundary_action_diagnostics(model, prior)
    DS.episode_event(logger, :decision; step, decision.stage, episode_stage, lookahead,
        planning_mode, planning_fit=fit, action=a, available_actions, decision.selection_gap,
        candidates=decision.action_results, selected_rows=nothing, prior, boundary_risks,
        decision.certified, decision.certificate_model, decision.samples)
    io = logger.terminal
    io === nothing && return
    println(io, "Step ", step, " | action ", a, " (", DS.action_name(a), ") | lookahead ", lookahead,
        " | draws ", decision.samples, " | certified ", decision.certified, " (", decision.certificate_model, ")")
    println(io, "  action values and bounds: ", decision.action_results)
    println(io, "  belief before: ", prior.size, " hypotheses")
    println(io, "  belief poses BEFORE action: ", prior.configurations)
    isempty(boundary_risks) || println(io, "  boundary risks: ", boundary_risks)
    flush(io)
end

function DS.log_posterior!(logger, model, b, bp, a, o, ::EpisodeDecision, step; filter_report=nothing)
    logger === nothing && return
    posterior = DS.belief_record(logger, bp; pomdp=model)
    DS.episode_event(logger, :belief_update; step, posterior, filter_report)
    io = logger.terminal
    io === nothing && return
    println(io, "  belief after: ", posterior.size, " hypotheses; top=",
        [(h.id, h.configuration.position, h.mode, round(h.probability; digits=4)) for h in posterior.top])
    println(io, "  mode probabilities: ", [(m.mode, round(m.probability; digits=4)) for m in posterior.modes])
    flush(io)
end

"""Run the shared drone simulator. Seed splitting matches the BAR-POMCP episode
runner for paired physical schedules, fault choices, and observation RNGs.
Each recorded decision includes its bounds and actual transition budget used.
An optional on_decision(step, decision) callback reports completed searches outside planning timing.
"""
function simulate_car_mcts(policy::CARPolicy; H::Int=30, N_f::Int=2, seed::Int=42,
                           fault_steps=nothing, fault_actions=nothing,
                           initial_state=DS.initial_adaptive_state(policy.model),
                           initial_belief=DS.ExactAdaptiveBelief(policy.model), on_decision=nothing,
                           logger=nothing, reward_io=nothing)
    master = MersenneTwister(seed)
    schedule_rng, fault_rng, observation_rng = (MersenneTwister(rand(master, UInt)) for _ in 1:3)
    env = DS.HiddenFaultEnvironment(H, N_f; fault_steps, fault_actions, schedule_rng,
                                    fault_rng, initial_mode=initial_state.mode)
    if logger !== nothing
        particles = policy.filter.particles
        DS.episode_event(logger, :configuration; seed, N_f, episode_horizon=H,
            planning_mode=:car_mcts, planning_lookahead=policy.horizon,
            policy.budget, policy.radius, policy.planning_particles, planner_seed=policy.seed,
            nominal_transition=:uniform_feasible_successors, parameter_learning=false,
            uncertainty=:total_variation,
            rewards=(; collision=-1.0, ordinary=0.0, goal=1.0),
            filtering=particles === nothing ? :exact_nominal_model : :configuration_stratified_particles,
            particle_count=particles, map=DS.episode_map_record(policy.model))
    end
    episode = EpisodePolicy(policy, H, NamedTuple[], on_decision)
    result = DS.simulate_adaptive(policy.model, episode, policy.filter, initial_belief;
        H, environment=env, initial_state, rng=observation_rng, logger, reward_io, planner_name="CAR-MCTS")
    return (; result..., decisions=episode.decisions)
end

end # module
