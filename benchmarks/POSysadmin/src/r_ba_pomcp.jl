module POSysadminRBAPOMCP

using Distributions: Categorical, Dirichlet
using POMDPTools: weighted_iterator
using Random: MersenneTwister, rand
import POMDPs
using ..POSysadmin: SysAdminPOMDP, DEFAULT_HORIZON

export SysAdminRBAPolicy, search

const PRIOR_ROW_COUNTS = 10_000.0
const DEFAULT_PARTICLES = 100
const RowKey = Tuple{Int,Int}
const CountKey = Tuple{Int,Int,Int}
const CategoricalRow = Categorical{Float64,Vector{Float64}}

struct TransitionPrior
    successors::Vector{Int}
    counts::Vector{Float64}
end

struct SysAdminPrior
    model::SysAdminPOMDP
    transitions::Dict{RowKey,TransitionPrior}
    observations::Dict{RowKey,NTuple{2,Float64}}
end

SysAdminPrior(model) = SysAdminPrior(model, Dict(), Dict())

function transition_prior(prior, s, a)
    return get!(prior.transitions, (s, a)) do
        successors = Int[]
        counts = Float64[]
        for (sp, p) in weighted_iterator(POMDPs.transition(prior.model, s, a))
            p > 0 || continue
            push!(successors, sp)
            push!(counts, PRIOR_ROW_COUNTS * p)
        end
        TransitionPrior(successors, counts)
    end
end

function observation_prior(prior, a, sp)
    return get!(prior.observations, (a, sp)) do
        sensor = POMDPs.observation(prior.model, a, sp)
        return (PRIOR_ROW_COUNTS * POMDPs.pdf(sensor, 0), PRIOR_ROW_COUNTS * POMDPs.pdf(sensor, 1))
    end
end

struct BAParticle
    state::Int
    transitions::Dict{CountKey,Int}
    observations::Dict{CountKey,Int}
end

BAParticle(state) = BAParticle(state, Dict(), Dict())

struct BAParticleBelief
    model::SysAdminPOMDP
    particles::Vector{BAParticle}

    function BAParticleBelief(model, particles)
        isempty(particles) && throw(ArgumentError("the particle belief must be nonempty"))
        return new(model, particles)
    end
end

Base.length(belief::BAParticleBelief) = length(belief.particles)

function transition_counts(row, particle, s, a)
    return [count + get(particle.transitions, (s, a, sp), 0)
            for (sp, count) in zip(row.successors, row.counts)]
end

function observation_counts(prior, particle, a, sp)
    failed, working = observation_prior(prior, a, sp)
    return (failed + get(particle.observations, (a, sp, 0), 0),
            working + get(particle.observations, (a, sp, 1), 0))
end

function updated_particle(parent, a, sp, o)
    transitions = copy(parent.transitions)
    observations = copy(parent.observations)
    transition = (parent.state, a, sp)
    observation = (a, sp, o)
    transitions[transition] = get(transitions, transition, 0) + 1
    observations[observation] = get(observations, observation, 0) + 1
    return BAParticle(sp, transitions, observations)
end

struct BARejectionUpdater <: POMDPs.Updater
    prior::SysAdminPrior
    particles::Int
    rng::MersenneTwister
end

function POMDPs.initialize_belief(updater::BARejectionUpdater, distribution)
    model = updater.prior.model
    particles = map(1:updater.particles) do _
        s = rand(updater.rng, distribution)
        POMDPs.stateindex(model, s)
        BAParticle(s)
    end
    return BAParticleBelief(model, particles)
end

function POMDPs.update(updater::BARejectionUpdater, belief::BAParticleBelief, a::Int, o::Int)
    prior, rng = updater.prior, updater.rng
    model = prior.model
    belief.model === model || throw(ArgumentError("belief belongs to a different model"))
    POMDPs.actionindex(model, a)
    POMDPs.obsindex(model, o)

    accepted = BAParticle[]
    sizehint!(accepted, updater.particles)
    proposals = Dict{Int,CategoricalRow}()
    while length(accepted) < updater.particles
        i = rand(rng, eachindex(belief.particles))
        parent = belief.particles[i]
        s = parent.state
        row = transition_prior(prior, s, a)
        predictive = get!(proposals, i) do
            counts = transition_counts(row, parent, s, a)
            Categorical(counts ./ sum(counts))
        end
        sp = row.successors[rand(rng, predictive)]
        failed, working = observation_counts(prior, parent, a, sp)
        reading = Int(rand(rng) < working / (failed + working))
        reading == o || continue
        push!(accepted, updated_particle(parent, a, sp, o))
    end
    return BAParticleBelief(model, accepted)
end

struct SysAdminRBAPolicy <: POMDPs.Policy
    model::SysAdminPOMDP
    prior::SysAdminPrior
    horizon::Int
    simulations::Int
    simulation_budget_mode::Symbol
    simulation_time_budget_seconds::Float64
    exploration::Float64
    particles::Int
    seed::Int
    rng::MersenneTwister

    function SysAdminRBAPolicy(model::SysAdminPOMDP; horizon::Int=DEFAULT_HORIZON,
            simulations::Int=128, simulation_budget_mode::Symbol=:simulations,
            simulation_time_budget_seconds::Real=1.0, exploration::Real=sqrt(2),
            particles::Int=DEFAULT_PARTICLES, seed::Int=1)
        horizon > 0 || throw(ArgumentError("lookahead must be positive"))
        if simulation_budget_mode === :simulations
            simulations > 0 || throw(ArgumentError("simulations must be positive"))
        elseif simulation_budget_mode === :time_budget
            isfinite(simulation_time_budget_seconds) && simulation_time_budget_seconds > 0 ||
                throw(ArgumentError("time budget must be finite and positive"))
        else
            throw(ArgumentError("simulation budget mode must be simulations or time_budget"))
        end
        isfinite(exploration) && exploration >= 0 || throw(ArgumentError("invalid exploration constant"))
        particles > 0 || throw(ArgumentError("particle count must be positive"))
        seed >= 0 || throw(ArgumentError("planner seed must be nonnegative"))
        return new(model, SysAdminPrior(model), horizon, simulations, simulation_budget_mode,
                   simulation_time_budget_seconds, exploration, particles, seed, MersenneTwister(seed))
    end
end

function POMDPs.updater(policy::SysAdminRBAPolicy)
    filter_seed = rand(MersenneTwister(policy.seed), UInt)
    return BARejectionUpdater(policy.prior, policy.particles, MersenneTwister(filter_seed))
end

# Both row caches live for exactly one simulated trajectory, including its rollout.
struct RootModel
    particle::BAParticle
    transitions::Dict{RowKey,CategoricalRow}
    observations::Dict{RowKey,Float64}
end

RootModel(particle) = RootModel(particle, Dict(), Dict())

function sampled_step(rng, prior, root_model, s, a)
    row = transition_prior(prior, s, a)
    transition = get!(root_model.transitions, (s, a)) do
        counts = transition_counts(row, root_model.particle, s, a)
        Categorical(length(counts) == 1 ? [1.0] : rand(rng, Dirichlet(counts)))
    end
    sp = row.successors[rand(rng, transition)]
    working = get!(root_model.observations, (a, sp)) do
        counts = observation_counts(prior, root_model.particle, a, sp)
        rand(rng, Dirichlet(collect(counts)))[2]
    end
    return sp, Int(rand(rng) < working)
end

mutable struct ActionStats
    visits::Int
    q::Float64
end

mutable struct HistoryNode
    visits::Int
    branches::Vector{ActionStats}
    children::Dict{Tuple{Int,Int},HistoryNode}
end

HistoryNode(model) = HistoryNode(0, [ActionStats(0, 0.0) for _ in POMDPs.actions(model)], Dict())

function ucb_index(rng, node, exploration)
    scores = map(node.branches) do branch
        branch.visits == 0 ? Inf : branch.q + exploration * sqrt(log1p(node.visits) / branch.visits)
    end
    return rand(rng, findall(==(maximum(scores)), scores))
end

function rollout(rng, prior, root_model, s, depth, discount)
    total, weight = 0.0, 1.0
    for _ in 1:depth
        a = rand(rng, POMDPs.actions(prior.model))
        sp, _ = sampled_step(rng, prior, root_model, s, a)
        total += weight * POMDPs.reward(prior.model, s, a, sp)
        s = sp
        weight *= discount
    end
    return total
end

function traverse!(rng, prior, root_model, node, s, depth, exploration, discount)
    i = ucb_index(rng, node, exploration)
    a = POMDPs.actions(prior.model)[i]
    sp, o = sampled_step(rng, prior, root_model, s, a)
    value = POMDPs.reward(prior.model, s, a, sp)
    if depth > 1
        child = get(node.children, (a, o), nothing)
        if isnothing(child)
            node.children[(a, o)] = HistoryNode(prior.model)
            value += discount * rollout(rng, prior, root_model, sp, depth - 1, discount)
        else
            value += discount * traverse!(rng, prior, root_model, child, sp, depth - 1, exploration, discount)
        end
    end
    node.visits += 1
    branch = node.branches[i]
    branch.visits += 1
    branch.q += (value - branch.q) / branch.visits
    return value
end

"""Build a fresh action-observation tree with one posterior model per simulation."""
function search(policy::SysAdminRBAPolicy, belief::BAParticleBelief;
                limit::Int=policy.horizon, clock=time_ns)
    belief.model === policy.model || throw(ArgumentError("belief belongs to a different model"))
    1 <= limit <= policy.horizon || throw(ArgumentError("invalid search depth limit"))
    root = HistoryNode(policy.model)
    rng = policy.rng
    discount = POMDPs.discount(policy.model)

    function run_simulation!()
        particle = rand(rng, belief.particles)
        traverse!(rng, policy.prior, RootModel(particle), root, particle.state, limit, policy.exploration, discount)
    end

    if policy.simulation_budget_mode === :simulations
        for _ in 1:policy.simulations
            run_simulation!()
        end
    else
        started = clock()
        elapsed = 0.0
        while elapsed < policy.simulation_time_budget_seconds
            run_simulation!()
            elapsed = (clock() - started) / 1e9
        end
    end

    visited = findall(branch -> branch.visits > 0, root.branches)
    best = maximum(i -> root.branches[i].q, visited)
    i = rand(rng, filter(i -> root.branches[i].q == best, visited))
    return (; action=POMDPs.actions(policy.model)[i], root, simulations_completed=root.visits, lookahead=limit)
end

POMDPs.action(policy::SysAdminRBAPolicy, belief::BAParticleBelief) = search(policy, belief).action

end # module
