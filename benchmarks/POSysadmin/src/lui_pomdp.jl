module POSysadminLUIPOMDP

using Random: MersenneTwister, rand
using POMDPTools: SparseCat, weighted_iterator
import POMDPs
import ..LUIPOMDP as LUI
using ..LUIPOMDP: LUIOptions, IntervalRow, prior_row, nominal_row, update_interval,
    interval_expectation, exploration_action
using ..POSysadmin: SysAdminPOMDP, DEFAULT_HORIZON

export LUIOptions, SysAdminLUIModel, SysAdminLUILearner, learn!, lui_decision, lui_updater

struct SysAdminLUIModel
    pomdp::SysAdminPOMDP
    options::LUIOptions
    destinations::Matrix{Vector{Int}}
    priors::Matrix{IntervalRow}
    nominal_priors::Matrix{Vector{Float64}}
    rewards::Matrix{Float64}
end

function SysAdminLUIModel(model::SysAdminPOMDP; options=LUIOptions())
    LUI.validate_options(options)
    states, actions = POMDPs.states(model), POMDPs.actions(model)
    # From the all-working mask, every successor mask is feasible.
    length(states) * options.epsilon <= 1 ||
        throw(ArgumentError("LUI epsilon is too large for a row with $(length(states)) successors"))
    priors_by_size = Dict{Int,IntervalRow}()
    nominals_by_size = Dict{Int,Vector{Float64}}()
    destinations = Matrix{Vector{Int}}(undef, length(actions), length(states))
    priors = similar(destinations, IntervalRow)
    nominal_priors = similar(destinations, Vector{Float64})
    for (si, s) in enumerate(states), (ai, a) in enumerate(actions)
        # The simulator supplies the feasible successors. Discard its probabilities.
        row = weighted_iterator(POMDPs.transition(model, s, a))
        successors = sort!([POMDPs.stateindex(model, sp) for (sp, p) in row if p > 0])
        n = length(successors)
        prior = get!(() -> prior_row(n, options), priors_by_size, n)
        destinations[ai, si] = successors
        priors[ai, si] = prior
        nominal_priors[ai, si] = get!(() -> nominal_row(prior), nominals_by_size, n)
    end
    # POSysadmin's transition reward depends on the action and successor only.
    rewards = [POMDPs.reward(model, first(states), a, sp) for sp in states, a in actions]
    return SysAdminLUIModel(model, options, destinations, priors, nominal_priors, rewards)
end

struct SysAdminLUIEstimator
    model::SysAdminLUIModel
    rows::Matrix{IntervalRow}
    nominal::Matrix{Vector{Float64}}
    visits::Dict{CartesianIndex{2},Int}
    pending::Dict{CartesianIndex{2},Vector{Int}}
end

SysAdminLUIEstimator(model::SysAdminLUIModel) = SysAdminLUIEstimator(model, copy(model.priors),
    copy(model.nominal_priors), Dict(), Dict())

struct SysAdminLUIUpdater <: POMDPs.Updater
    estimator::SysAdminLUIEstimator
end

function POMDPs.initialize_belief(updater::SysAdminLUIUpdater, distribution)
    model = updater.estimator.model.pomdp
    belief = zeros(length(POMDPs.states(model)))
    for (s, p) in weighted_iterator(distribution)
        belief[POMDPs.stateindex(model, s)] += p
    end
    return belief ./ sum(belief)
end

function POMDPs.update(updater::SysAdminLUIUpdater, belief::Vector{Float64}, a::Int, o::Int)
    estimator = updater.estimator
    (; pomdp, destinations) = estimator.model
    ai = POMDPs.actionindex(pomdp, a)
    POMDPs.obsindex(pomdp, o)
    next = zeros(length(belief))
    for si in eachindex(belief)
        iszero(belief[si]) && continue
        for (spi, p) in zip(destinations[ai, si], estimator.nominal[ai, si])
            next[spi] += belief[si] * p
        end
    end
    for (spi, sp) in enumerate(POMDPs.states(pomdp))
        next[spi] *= POMDPs.pdf(POMDPs.observation(pomdp, a, sp), o)
    end
    return next ./ sum(next)
end

# Given the successor, the observation likelihood cancels from the predecessor weights.
function sample_predecessor(estimator, rng, belief, ai, spi)
    weights = zeros(length(belief))
    for si in eachindex(belief)
        iszero(belief[si]) && continue
        destinations = estimator.model.destinations[ai, si]
        j = searchsortedfirst(destinations, spi)
        if j <= length(destinations) && destinations[j] == spi
            weights[si] = belief[si] * estimator.nominal[ai, si][j]
        end
    end
    return rand(rng, SparseCat(eachindex(weights), weights))
end

function collect_trajectory!(estimator, beliefs, actions, rng)
    length(beliefs) == length(actions) + 1 ||
        throw(ArgumentError("expected the initial belief and one posterior per action"))
    pomdp = estimator.model.pomdp
    final = last(beliefs)
    spi = rand(rng, SparseCat(eachindex(final), final))
    for step in reverse(eachindex(actions))
        ai = POMDPs.actionindex(pomdp, actions[step])
        si = sample_predecessor(estimator, rng, beliefs[step], ai, spi)
        key = CartesianIndex(ai, si)
        destinations = estimator.model.destinations[key]
        if length(destinations) > 1
            counts = get!(() -> zeros(Int, length(destinations)), estimator.pending, key)
            counts[searchsortedfirst(destinations, spi)] += 1
        end
        spi = si
    end
    return nothing
end

epoch_ready(estimator) = any(sum(counts) >= get(estimator.visits, key, 1)
                             for (key, counts) in estimator.pending)

function commit_epoch!(estimator)
    updates = Dict(key => update_interval(estimator.rows[key], counts, estimator.model.options)
                   for (key, counts) in estimator.pending)
    for (key, row) in updates
        estimator.rows[key] = row
        estimator.nominal[key] = nominal_row(row)
        estimator.visits[key] = get(estimator.visits, key, 0) + sum(estimator.pending[key])
    end
    empty!(estimator.pending)
    return nothing
end

function solve_values(estimator, horizon; optimistic)
    (; pomdp, destinations, rewards) = estimator.model
    values = zeros(size(destinations)..., horizon)
    previous = zeros(size(destinations, 2))
    costs = similar(previous)
    permutation = Vector{Int}(undef, length(previous))
    ranks = similar(permutation)
    order = similar(permutation)
    gamma = POMDPs.discount(pomdp)
    for h in 1:horizon
        for ai in axes(destinations, 1)
            @views @. costs = rewards[:, ai] + gamma * previous
            sortperm!(permutation, costs; rev=optimistic)
            for (rank, si) in enumerate(permutation)
                ranks[si] = rank
            end
            for si in axes(destinations, 2)
                values[ai, si, h] = interval_expectation(estimator.rows[ai, si], costs,
                    destinations[ai, si], ranks, order)
            end
        end
        for si in eachindex(previous)
            previous[si] = maximum(@view values[:, si, h])
        end
    end
    return values
end

mutable struct SysAdminLUILearner
    estimator::SysAdminLUIEstimator
    horizon::Int
    robust::Array{Float64,3}
    optimistic::Array{Float64,3}
    sampling_values::Array{Float64,3}
    epochs::Int
    trajectories::Int
    training_seconds::Float64
    initial_solve_seconds::Float64
    epoch_solve_seconds::Float64
end

function SysAdminLUILearner(model::SysAdminLUIModel; horizon::Int=DEFAULT_HORIZON)
    horizon > 0 || throw(ArgumentError("lookahead must be positive"))
    estimator = SysAdminLUIEstimator(model)
    elapsed = @elapsed begin
        robust = solve_values(estimator, horizon; optimistic=false)
        optimistic = solve_values(estimator, horizon; optimistic=true)
    end
    return SysAdminLUILearner(estimator, horizon, robust, optimistic, optimistic, 0, 0, 0.0, elapsed, 0.0)
end

lui_updater(learner::SysAdminLUILearner) = SysAdminLUIUpdater(learner.estimator)

function lui_decision(learner, belief; limit=learner.horizon, exploration_rng=nothing)
    exploring = exploration_rng !== nothing
    table = exploring ? learner.sampling_values : learner.robust
    values = view(table, :, :, limit) * belief
    model = learner.estimator.model
    actions = POMDPs.actions(model.pomdp)
    index = argmax(values)
    if exploring
        index = exploration_action(index, length(actions), model.options.exploration_weight, exploration_rng)
    end
    return (; action=actions[index], action_results=[(; action, value) for (action, value) in zip(actions, values)])
end

"""Train on optimistic episodes, updating the interval model between trajectories."""
function learn!(simulate, learner; trajectories::Int, seed::Int, planner_seed::Int,
                on_checkpoint=_ -> nothing, on_trajectory=_ -> nothing)
    trajectories >= 0 || throw(ArgumentError("training trajectories must be nonnegative"))
    environment_seeds = MersenneTwister(seed)
    policy_seeds = MersenneTwister(planner_seed)
    smoothing_rng = MersenneTwister(rand(policy_seeds, UInt))
    estimator = learner.estimator
    on_checkpoint(learner)
    for k in 1:trajectories
        simulation_seed = rand(environment_seeds, UInt)
        exploration_seed = rand(policy_seeds, UInt)
        training_seconds = @elapsed begin
            episode = simulate(learner, simulation_seed, MersenneTwister(exploration_seed))
            collect_trajectory!(estimator, episode.beliefs, episode.actions, smoothing_rng)
        end
        learner.training_seconds += training_seconds
        learner.trajectories += 1
        on_trajectory((; trajectory=learner.trajectories, simulation_seed, exploration_seed,
            episode.steps, episode.total_reward, episode.discounted_reward, training_seconds))
        if !isempty(estimator.pending) && (epoch_ready(estimator) || k == trajectories)
            learner.training_seconds += @elapsed commit_epoch!(estimator)
            previous_optimistic = learner.optimistic
            learner.epoch_solve_seconds += @elapsed begin
                learner.robust = solve_values(estimator, learner.horizon; optimistic=false)
                learner.optimistic = solve_values(estimator, learner.horizon; optimistic=true)
            end
            learner.sampling_values = estimator.model.options.semantics === :reference ?
                previous_optimistic : learner.optimistic
            learner.epochs += 1
            on_checkpoint(learner)
        end
    end
    return learner
end

end # module
