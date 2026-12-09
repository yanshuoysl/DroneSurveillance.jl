if !isdefined(@__MODULE__, :DroneSurveillanceAdaptive)
    include("DroneSurveillanceAdaptive.jl")
end

module RBAPOMCP

import ..DroneSurveillanceAdaptive as DS
import POMDPs
using Distributions: Categorical, Dirichlet, pdf
using POMDPTools: SparseCat
using Random

export RBAPolicy, BAParticleBelief, initial_belief, search, simulate_r_ba_pomcp

const DroneModel = DS.DroneSurveillancePOMDP
const StateAction = Tuple{DS.DSState,DS.FaultMode,Int}
const Destination = Tuple{DS.DSState,DS.FaultMode}
const CameraDistribution = SparseCat{Vector{DS.DSObservation},Vector{Float64}}

"""An equally weighted collection of configuration, mode, and count histories."""
struct BAParticleBelief
    particles::Vector{DS.AdaptiveState}

    function BAParticleBelief(particles::Vector{DS.AdaptiveState})
        isempty(particles) && throw(ArgumentError("the particle belief must be nonempty"))
        return new(particles)
    end
end

Base.length(b::BAParticleBelief) = length(b.particles)
Base.rand(rng::AbstractRNG, b::BAParticleBelief) = rand(rng, b.particles)

struct RBAPolicy <: POMDPs.Policy
    model::DroneModel
    simulations::Int
    simulation_budget_mode::Symbol
    simulation_time_budget_seconds::Float64
    horizon::Int
    exploration::Float64
    particles::Int
    seed::Int
end

function RBAPolicy(model::DroneModel; simulations::Int=384, horizon::Int=10,
                   exploration::Real=sqrt(2), particles::Int=128, seed::Int=1,
                   simulation_budget_mode::Symbol=:simulations,
                   simulation_time_budget_seconds::Real=1.0)
    budget_seconds = Float64(simulation_time_budget_seconds)
    if simulation_budget_mode === :simulations
        simulations > 0 || throw(ArgumentError("simulations must be positive"))
    elseif simulation_budget_mode === :time_budget
        isfinite(budget_seconds) && budget_seconds > 0 ||
            throw(ArgumentError("simulation_time_budget_seconds must be finite and positive"))
    else
        throw(ArgumentError("simulation_budget_mode must be simulations or time_budget"))
    end
    horizon >= 0 || throw(ArgumentError("lookahead must be nonnegative"))
    particles > 0 || throw(ArgumentError("particle count must be positive"))
    seed >= 0 || throw(ArgumentError("planner seed must be nonnegative"))
    isfinite(Float64(exploration)) && exploration >= 0 ||
        throw(ArgumentError("exploration must be finite and nonnegative"))
    return RBAPolicy(model, simulations, simulation_budget_mode, budget_seconds,
                     horizon, Float64(exploration), particles, seed)
end

"""Initialize the known start configuration, nominal mode, and all-two transition prior."""
initial_belief(p::RBAPolicy) = BAParticleBelief(fill(DS.initial_adaptive_state(p.model), p.particles))

# These caches hold map support and the known sensor, shared across trajectories.
struct DroneDynamics
    model::DroneModel
    successors::Dict{StateAction,Vector{Destination}}
    cameras::Dict{DS.DSState,CameraDistribution}
end
DroneDynamics(model) = DroneDynamics(model, Dict(), Dict())

successors(dynamics::DroneDynamics, key::StateAction) = get!(dynamics.successors, key) do
    DS.feasible_successors(dynamics.model, key...)
end

function camera(dynamics::DroneDynamics, a::Int, sp::DS.AdaptiveState)
    DS.is_terminal(sp) && return POMDPs.observation(dynamics.model, a, sp)
    # The drone's camera depends only on the destination configuration.
    return get!(dynamics.cameras, sp.config) do
        POMDPs.observation(dynamics.model, a, sp.config)
    end
end

# One independent draw of D = T * O per trajectory. Draw each T row on
# first use and keep it for the rest of both traversal and rollout.
struct RootModel
    counts::DS.DirichletCounts
    rows::Dict{StateAction,Categorical{Float64,Vector{Float64}}}
end
RootModel(counts) = RootModel(counts, Dict())

function sampled_step(rng::AbstractRNG, dynamics::DroneDynamics, root_model::RootModel,
                      s::DS.AdaptiveState, a::Int)
    key = (s.config, s.mode, a)
    destinations = successors(dynamics, key)
    row = get!(root_model.rows, key) do
        alpha = DS.count_row(root_model.counts, key..., destinations)
        Categorical(rand(rng, Dirichlet(Float64.(alpha))))
    end
    config, mode = destinations[rand(rng, row)]
    sp = DS.adaptive_state(dynamics.model, config, mode, root_model.counts)
    o = rand(rng, camera(dynamics, a, sp))
    return sp, o
end

# BAR-POMCP's reach-avoid reward, evaluated on realized transitions.
function transition_reward(::DroneModel, s, _, sp)
    DS.is_terminal(s) && return 0.0
    DS.is_unsafe(sp) && return -1.0
    return Float64(DS.is_goal(sp))
end

mutable struct HistoryNode
    visits::Int
    action_visits::Vector{Int}
    values::Vector{Float64}
    children::Dict{Tuple{Int,DS.DSObservation},HistoryNode}
end
HistoryNode(n_actions) = HistoryNode(0, zeros(Int, n_actions), zeros(n_actions), Dict())

function ucb_action(rng, node, exploration)
    scores = map(eachindex(node.values)) do a
        n = node.action_visits[a]
        n == 0 ? Inf : node.values[a] + exploration * sqrt(log1p(node.visits) / n)
    end
    return rand(rng, findall(==(maximum(scores)), scores))
end

function rollout(rng, dynamics, root_model, s, depth, discount)
    total, weight = 0.0, 1.0
    for _ in 1:depth
        a = rand(rng, POMDPs.actions(dynamics.model))
        sp, _ = sampled_step(rng, dynamics, root_model, s, a)
        total += weight * transition_reward(dynamics.model, s, a, sp)
        DS.is_terminal(sp) && break
        s = sp
        weight *= discount
    end
    return total
end

function traverse!(rng, dynamics, root_model, node, s, depth, exploration, discount)
    depth == 0 && return 0.0
    a = ucb_action(rng, node, exploration)
    sp, o = sampled_step(rng, dynamics, root_model, s, a)
    value = transition_reward(dynamics.model, s, a, sp)
    if !DS.is_terminal(sp)
        child = get(node.children, (a, o), nothing)
        if child === nothing
            node.children[(a, o)] = HistoryNode(length(node.values))
            value += discount * rollout(rng, dynamics, root_model, sp, depth - 1, discount)
        else
            value += discount * traverse!(rng, dynamics, root_model, child, sp, depth - 1, exploration, discount)
        end
    end
    node.visits += 1
    node.action_visits[a] += 1
    node.values[a] += (value - node.values[a]) / node.action_visits[a]
    return value
end

"""Build a fresh UCT tree with Algorithm 4 and return the greedy action and simulation statistics."""
function search(p::RBAPolicy, b::BAParticleBelief; limit::Int=p.horizon,
                rng::AbstractRNG=MersenneTwister(p.seed), clock=time_ns)
    0 <= limit <= p.horizon || throw(ArgumentError("invalid search depth limit"))
    any(DS.is_terminal, b.particles) && throw(ArgumentError("search requires active particles"))
    dynamics = DroneDynamics(p.model)
    root = HistoryNode(length(POMDPs.actions(p.model)))
    discount = POMDPs.discount(p.model)
    function run_simulation!()
        s = rand(rng, b)
        traverse!(rng, dynamics, RootModel(s.counts), root, s, limit, p.exploration, discount)
    end

    started_at = clock()
    if p.simulation_budget_mode === :simulations
        for _ in 1:p.simulations
            run_simulation!()
        end
        simulations_completed = p.simulations
        simulation_elapsed_seconds = (clock() - started_at) / 1e9
    else
        simulations_completed = 0
        simulation_elapsed_seconds = 0.0
        # Finish the current trajectory before checking the deadline.
        while limit > 0 && simulation_elapsed_seconds < p.simulation_time_budget_seconds
            run_simulation!()
            simulations_completed += 1
            simulation_elapsed_seconds = (clock() - started_at) / 1e9
        end
    end
    a = rand(rng, findall(==(maximum(root.values)), root.values))
    return (; action=a, root, simulations_completed, simulation_elapsed_seconds)
end

POMDPs.action(p::RBAPolicy, b::BAParticleBelief) = search(p, b).action

struct BARejectionUpdater <: POMDPs.Updater
    model::DroneModel
    rng::MersenneTwister
end

POMDPs.updater(p::RBAPolicy) = BARejectionUpdater(p.model, MersenneTwister(rand(MersenneTwister(p.seed), UInt)))

function POMDPs.update(up::BARejectionUpdater, b::BAParticleBelief, a::Int, o::DS.DSObservation)
    a in POMDPs.actions(up.model) || throw(ArgumentError("invalid drone action $a"))
    # The original episode procedure skips belief updates on termination.
    o == DS.TERMINAL_OBSERVATION && return b
    any(DS.is_terminal, b.particles) && throw(ArgumentError("filtering requires active particles"))
    dynamics = DroneDynamics(up.model)
    # Avoid an infinite rejection loop if the finite cloud lost all compatible states.
    supported = any(b.particles) do s
        any(successors(dynamics, (s.config, s.mode, a))) do (config, mode)
            sp = DS.adaptive_state(up.model, config, mode, s.counts)
            pdf(camera(dynamics, a, sp), o) > 0
        end
    end
    supported || throw(ArgumentError("camera observation $(Tuple(o)) has zero support in the particle belief"))

    accepted = DS.AdaptiveState[]
    sizehint!(accepted, length(b))
    while length(accepted) < length(b)
        s = rand(up.rng, b)
        key = (s.config, s.mode, a)
        destinations = successors(dynamics, key)
        alpha = DS.count_row(s.counts, key..., destinations)
        # The posterior predictive is the marginal of a single Dirichlet draw and step.
        config, mode = destinations[rand(up.rng, Categorical(alpha ./ sum(alpha)))]
        sp = DS.adaptive_state(up.model, config, mode, s.counts)
        rand(up.rng, camera(dynamics, a, sp)) == o || continue
        counts = DS.increment_count(s.counts, DS.CountKey(key..., config, mode))
        push!(accepted, DS.adaptive_state(up.model, config, mode, counts))
    end
    return BAParticleBelief(accepted)
end

mutable struct EpisodePolicy <: POMDPs.Policy
    policy::RBAPolicy
    remaining::Int
    rng::MersenneTwister
    decision::Union{Nothing,NamedTuple}
    simulations_completed::Int
end

function POMDPs.action(p::EpisodePolicy, b::BAParticleBelief)
    lookahead = min(p.remaining, p.policy.horizon)
    result = search(p.policy, b; limit=lookahead, rng=p.rng)
    a, root = result.action, result.root
    action_results = [(; action, value, visits=root.action_visits[action])
                      for (action, value) in enumerate(root.values)]
    p.decision = (; stage=0, value=root.values[a], selection_gap=nothing, action_results,
        result.simulations_completed, result.simulation_elapsed_seconds)
    p.simulations_completed += result.simulations_completed
    p.remaining -= 1
    return a
end

function DS.episode_planning_record(p::EpisodePolicy, steps)
    return (; decision=p.decision, episode_stage=steps, lookahead=min(p.remaining + 1, p.policy.horizon),
            mode=:r_ba_pomcp, fit=nothing)
end

function DS.log_decision!(logger, p::DroneModel, b::BAParticleBelief, a, decision::NamedTuple, step;
                          episode_stage=nothing, lookahead=nothing, planning_mode=nothing, fit=nothing)
    logger === nothing && return
    candidates = decision.action_results
    DS.episode_event(logger, :decision; step, stage=decision.stage,
        episode_stage, lookahead, planning_mode, planning_fit=fit,
        action=a, available_actions=collect(POMDPs.actions(p)), selection_gap=decision.selection_gap,
        decision.simulations_completed, decision.simulation_elapsed_seconds,
        candidates, selected_rows=nothing, prior=nothing, boundary_risks=nothing)
    if logger.terminal !== nothing
        println(logger.terminal, "Step ", step, ": action=", a, " (", DS.action_name(a), ")",
            "; episode_stage=", episode_stage, ", L=", lookahead)
        println(logger.terminal, "  action values: ", [(c.action, round(c.value; digits=6)) for c in candidates])
        println(logger.terminal, "  action visits: ", [(c.action, c.visits) for c in candidates])
        println(logger.terminal, "  simulations: ", decision.simulations_completed,
            " in ", round(decision.simulation_elapsed_seconds; digits=6), " s")
        flush(logger.terminal)
    end
    return nothing
end

# The simulator's generic posterior logger uses selected model rows for branch details.
function DS.log_posterior!(logger, p::DroneModel, b::BAParticleBelief, bp, a, o, decision::NamedTuple, step;
                           filter_report=nothing)
    return DS.episode_event(logger, :belief_update; step, posterior=nothing, filter_report)
end

"""Run R-BA-POMCP against the existing hidden-fault simulator with signed rewards."""
function simulate_r_ba_pomcp(p::RBAPolicy; H::Int=100, N_f::Int=2, seed::Int=42,
        fault_steps=nothing, fault_actions=nothing,
        initial_state::DS.AdaptiveState=DS.initial_adaptive_state(p.model),
        belief::BAParticleBelief=initial_belief(p), logger=nothing, reward_io=nothing)
    seed >= 0 || throw(ArgumentError("simulation seed must be nonnegative"))
    length(belief) == p.particles || throw(ArgumentError("initial belief must have $(p.particles) particles"))
    master = MersenneTwister(seed)
    schedule_rng, fault_rng, observation_rng = (MersenneTwister(rand(master, UInt)) for _ in 1:3)
    env = DS.HiddenFaultEnvironment(H, N_f; fault_steps, fault_actions, initial_mode=initial_state.mode,
                                    schedule_rng, fault_rng)
    DS.episode_event(logger, :configuration; seed, N_f, episode_horizon=H,
        planning_mode=:r_ba_pomcp, planning_lookahead=p.horizon,
        simulations=p.simulations, p.simulation_budget_mode, p.simulation_time_budget_seconds,
        planner_seed=p.seed, exploration=p.exploration,
        rewards=(; collision=-1.0, ordinary=0.0, goal=1.0),
        filtering=:rejection_sampling, particle_count=p.particles, map=DS.episode_map_record(p.model))
    policy = EpisodePolicy(p, H, MersenneTwister(p.seed), nothing, 0)
    result = DS.simulate_adaptive(p.model, policy, POMDPs.updater(p), belief;
        H, environment=env, initial_state, rng=observation_rng, logger, reward_io,
        planner_name="R-BA-POMCP", reward_function=transition_reward)
    return (; result..., fault_steps=env.fault_steps, policy.simulations_completed)
end

end # module
