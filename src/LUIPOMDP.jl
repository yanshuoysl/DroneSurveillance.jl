if !isdefined(@__MODULE__, :DroneSurveillanceAdaptive)
    include("DroneSurveillanceAdaptive.jl")
end

module LUIPOMDP

using Random
using Distributions: Categorical
using POMDPs
import ..DroneSurveillanceAdaptive as DS

export LUIOptions, LUIModel, LUILearner, learn!, simulate_lui

Base.@kwdef struct LUIOptions
    epsilon::Float64 = 1e-4
    strength::Tuple{Int,Int} = (5, 10)
    strength_cap::Tuple{Int,Int} = (typemax(Int), typemax(Int))
    exploration_weight::Float64 = 0.8
    semantics::Symbol = :paper
end

function validate_options(options)
    (; epsilon, strength, strength_cap, exploration_weight, semantics) = options
    isfinite(epsilon) && 0 < epsilon <= 0.5 || throw(ArgumentError("invalid LUI epsilon"))
    1 <= strength[1] <= strength[2] || throw(ArgumentError("invalid prior strength interval"))
    strength_cap[1] >= strength[1] && strength_cap[2] >= max(strength[2], strength_cap[1]) ||
        throw(ArgumentError("invalid strength cap"))
    0 <= exploration_weight <= 1 || throw(ArgumentError("exploration weight must lie in [0, 1]"))
    semantics in (:paper, :reference) || throw(ArgumentError("LUI semantics must be paper or reference"))
end

struct IntervalRow
    lower::Vector{Float64}
    upper::Vector{Float64}
    strength::Tuple{Int,Int}
end

function prior_row(n, options)
    n == 1 && return IntervalRow([1.0], [1.0], options.strength)
    n * options.epsilon <= 1 || throw(ArgumentError("LUI epsilon is too large for a row with $n successors"))
    return IntervalRow(fill(options.epsilon, n), fill(1 - options.epsilon, n), options.strength)
end

# Definition 3 and §5.4 of Suilen et al. (NeurIPS 2022). The optional reference
# semantics preserve the released Java conflict tests and common strength cap.
function update_interval(row::IntervalRow, counts::AbstractVector{<:Integer}, options::LUIOptions)
    length(counts) == length(row.lower) && all(>=(0), counts) ||
        throw(ArgumentError("expected one nonnegative count per successor"))
    total = sum(counts)
    (total == 0 || length(counts) == 1) && return row
    reference = options.semantics == :reference
    lower_conflict = upper_conflict = false
    for j in eachindex(counts)
        reference && counts[j] == 0 && continue
        frequency = reference ? counts[j] ÷ total : counts[j] / total
        lower_conflict |= frequency < row.lower[j]
        upper_conflict |= frequency > row.upper[j]
    end
    weak, strong = row.strength
    lower_weight = lower_conflict ? weak : strong
    upper_weight = upper_conflict ? weak : strong
    lower = (lower_weight .* row.lower .+ counts) ./ (Float64(lower_weight) + total)
    upper = (upper_weight .* row.upper .+ counts) ./ (Float64(upper_weight) + total)
    lower_cap, upper_cap = options.strength_cap
    reference && (upper_cap = lower_cap)
    add_capped(n, cap) = n >= cap ? cap : n + min(total, cap - n)
    strength = (add_capped(weak, lower_cap), add_capped(strong, upper_cap))
    all(lower .<= upper) && sum(lower) <= 1 + 1e-12 && sum(upper) >= 1 - 1e-12 ||
        throw(ArgumentError("LUI $(options.semantics) update produced an infeasible interval row"))
    return IntervalRow(lower, upper, strength)
end

const PhysicalKey = Tuple{DS.DSState,DS.FaultMode}

struct LUIModel
    pomdp::DS.DroneSurveillancePOMDP
    max_faults::Int
    states::Vector{DS.AdaptiveState}
    state_ids::Dict{PhysicalKey,Int}
    destinations::Vector{Vector{Int}}
    priors::Vector{IntervalRow}
    rewards::Vector{Float64}
    active::Vector{Int}
    options::LUIOptions
end

row_index(state, action) = (state - 1) * DS.N_ACTIONS + action
physical_key(s) = (s.config, s.mode)

function LUIModel(pomdp; max_faults::Int=2, options=LUIOptions())
    validate_options(options)
    max_faults >= 0 || throw(ArgumentError("max_faults must be nonnegative"))
    initial = DS.initial_adaptive_state(pomdp)
    states = [initial]
    ids = Dict(physical_key(initial) => 1)
    destinations = Vector{Int}[]
    priors = IntervalRow[]
    rewards = Float64[]
    active = Int[]

    state = 1
    while state <= length(states)
        s = states[state]
        terminal = DS.is_terminal(s)
        terminal || push!(active, state)
        push!(rewards, DS.is_goal(s) ? 1.0 : DS.is_unsafe(s) ? -1.0 : 0.0)
        for a in actions(pomdp)
            successors = Int[]
            if terminal
                push!(successors, state)
            else
                commanded = DS.commanded_config(s.config, a)
                # Known actuator mechanics and the set of possible fault modes.
                # Fault times and the particular failed action are hidden.
                for mode in DS.successor_modes(s.mode)
                    count(identity, mode) <= max_faults || continue
                    config = DS.is_failed(mode, a) ? s.config : commanded
                    sp = DS.adaptive_state(pomdp, config, mode)
                    id = get!(ids, physical_key(sp)) do
                        push!(states, sp)
                        length(states)
                    end
                    push!(successors, id)
                end
            end
            push!(destinations, successors)
            push!(priors, prior_row(length(successors), options))
        end
        state += 1
    end
    return LUIModel(pomdp, max_faults, states, ids, destinations, priors, rewards, active, options)
end

# PRISM's interval Bellman operation: start at the lower bounds and fill the
# remaining mass in ascending (pessimistic) or descending (optimistic) order.
function interval_expectation(row, costs, destinations, ranks, order)
    length(destinations) == 1 && return costs[only(destinations)]
    anchor = costs[first(destinations)]
    expected, remaining = 0.0, 1.0
    for j in eachindex(destinations)
        expected += row.lower[j] * (costs[destinations[j]] - anchor)
        remaining -= row.lower[j]
        position = j
        while position > 1 && ranks[destinations[order[position - 1]]] > ranks[destinations[j]]
            order[position] = order[position - 1]
            position -= 1
        end
        order[position] = j
    end
    for i in eachindex(destinations)
        remaining <= 0 && break
        j = order[i]
        extra = min(remaining, row.upper[j] - row.lower[j])
        expected += extra * (costs[destinations[j]] - anchor)
        remaining -= extra
    end
    low, high = minmax(costs[destinations[order[1]]], costs[destinations[order[length(destinations)]]])
    return clamp(anchor + expected, low, high)
end

function interval_action_values(model::LUIModel, rows, horizon::Int; optimistic::Bool)
    horizon >= 0 || throw(ArgumentError("horizon must be nonnegative"))
    n = length(model.states)
    values = zeros(DS.N_ACTIONS, n, horizon)
    previous = zeros(n)
    costs = similar(previous)
    permutation = collect(1:n)
    ranks = similar(permutation)
    order = Vector{Int}(undef, maximum(length, model.destinations))
    gamma = discount(model.pomdp)
    for h in 1:horizon
        @. costs = model.rewards + gamma * previous
        sortperm!(permutation, costs; rev=optimistic)
        for (rank, state) in enumerate(permutation)
            ranks[state] = rank
        end
        for state in model.active
            best = -Inf
            for a in actions(model.pomdp)
                i = row_index(state, a)
                q = interval_expectation(rows[i], costs, model.destinations[i], ranks, order)
                values[a, state, h] = q
                best = max(best, q)
            end
            previous[state] = best
        end
    end
    return values
end

"""Feasible nominal choice for filtering, using the same fraction of each interval's slack."""
function nominal_row(row::IntervalRow)
    slack = row.upper .- row.lower
    spread = sum(slack)
    iszero(spread) && return copy(row.lower)
    fraction = clamp((1 - sum(row.lower)) / spread, 0.0, 1.0)
    return row.lower .+ fraction .* slack
end

mutable struct LUIEstimator
    model::LUIModel
    rows::Vector{IntervalRow}
    accumulated::Dict{Int,Vector{Int}}
    pending::Dict{Int,Vector{Int}}
end

LUIEstimator(model) = LUIEstimator(model, copy(model.priors),
    Dict{Int,Vector{Int}}(), Dict{Int,Vector{Int}}())

# Full transitions are latent. A sampled end-of-trajectory hyperstate contains
# the realized integer increments for that complete observation history.
function collect_trajectory!(estimator, trajectory_counts::DS.DirichletCounts)
    model = estimator.model
    for (key, count) in trajectory_counts.increments
        state = model.state_ids[(key.config, key.mode)]
        i = row_index(state, key.action)
        destinations = model.destinations[i]
        destination = model.state_ids[(key.next_config, key.next_mode)]
        j = findfirst(==(destination), destinations)
        j === nothing && throw(ArgumentError("trajectory contains a transition outside the LUI graph"))
        length(destinations) == 1 && continue
        counts = get!(() -> zeros(Int, length(destinations)), estimator.pending, i)
        counts[j] += count
    end
    return nothing
end

# Supplement Algorithm 1 stores both counters and tests the state-action count.
# A previously unsampled row triggers on its first visit (LUIaard's default 1).
function epoch_ready(estimator)
    for (i, counts) in estimator.pending
        previous = get(estimator.accumulated, i, nothing)
        sum(counts) >= (previous === nothing ? 1 : sum(previous)) && return true
    end
    return false
end

function commit_epoch!(estimator)
    updates = Dict(i => update_interval(estimator.rows[i], counts, estimator.model.options)
                   for (i, counts) in estimator.pending)
    samples = 0
    for (i, counts) in estimator.pending
        estimator.rows[i] = updates[i]
        accumulated = get!(() -> zeros(Int, length(counts)), estimator.accumulated, i)
        accumulated .+= counts
        samples += sum(counts)
    end
    empty!(estimator.pending)
    return samples
end

include("lui_pomdp_episode.jl")

end
