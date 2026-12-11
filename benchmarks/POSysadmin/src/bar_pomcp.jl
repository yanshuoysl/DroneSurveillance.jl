module POSysadminBARPOMCP

using Random: MersenneTwister, rand
using LinearAlgebra: dot
using POMDPTools: SparseCat, weighted_iterator
using POMDPs: pdf
import POMDPs
import ..BARPOMCP
using ..BARPOMCP: @measure_component
using ..DroneSurveillanceAdaptive: BetaCDFRegion, belief_logadd, belief_logtotal,
    feasible_cdf_probabilities
using ..POSysadmin: SysAdminPOMDP, DEFAULT_HORIZON

export SysAdminBARPolicy, SysAdminBelief, plan_action!, fit_warmup_counts

const PRIOR_COUNT = 2.0
const TrainingCounts = Dict{NTuple{3,Int},Float64}
const CountEntry = NTuple{4,Int} # source, action, successor, increment over the prior

struct Hyperstate
    state::Int
    increments::Tuple{Vararg{CountEntry}}
end

Base.:(==)(a::Hyperstate, b::Hyperstate) = a.state == b.state && a.increments == b.increments
Base.isequal(a::Hyperstate, b::Hyperstate) = a == b
Base.hash(s::Hyperstate, h::UInt) = hash((s.state, s.increments), h)

function count_successor(parent, a, sp)
    transition = (parent.state, a, sp)
    entries = CountEntry[parent.increments...]
    index = findfirst(e -> (e[1], e[2], e[3]) == transition, entries)
    if isnothing(index)
        push!(entries, (transition..., 1))
        sort!(entries)
    else
        entries[index] = (transition..., entries[index][4] + 1)
    end
    return Hyperstate(sp, Tuple(entries))
end

struct SysAdminBelief
    model::SysAdminPOMDP
    logprobs::Dict{Hyperstate,Float64}

    function SysAdminBelief(model, masses)
        total = belief_logtotal(masses)
        return new(model, Dict(key => mass - total for (key, mass) in masses))
    end
end

Base.length(b::SysAdminBelief) = length(b.logprobs)

struct SelectedRow
    successors::Vector{Int}
    probabilities::Vector{Float64}
end

struct PreparedRows
    prior::SysAdminBelief
    action::Int
    rows::Dict{Hyperstate,SelectedRow}
end

mutable struct SysAdminUpdater <: POMDPs.Updater
    model::SysAdminPOMDP
    pending::Union{Nothing,PreparedRows}
end

function POMDPs.initialize_belief(up::SysAdminUpdater, distribution)
    masses = Dict{Hyperstate,Float64}()
    for (s, p) in weighted_iterator(distribution)
        POMDPs.stateindex(up.model, s)
        p > 0 || continue
        key = Hyperstate(s, ())
        masses[key] = belief_logadd(get(masses, key, -Inf), log(p))
    end
    belief = SysAdminBelief(up.model, masses)
    up.pending = nothing
    return belief
end

function POMDPs.update(up::SysAdminUpdater, b::SysAdminBelief, a::Int, o::Int)
    selection = up.pending
    isnothing(selection) && throw(ArgumentError("plan an action before updating the belief"))
    selection.prior.logprobs === b.logprobs && selection.action == a ||
        throw(ArgumentError("selected rows belong to a different belief or action"))
    POMDPs.obsindex(up.model, o)

    masses = Dict{Hyperstate,Float64}()
    likelihoods = Dict{Int,Float64}()
    for (parent, mass) in b.logprobs
        row = selection.rows[parent]
        for (sp, p) in zip(row.successors, row.probabilities)
            p > 0 || continue
            likelihood = get!(likelihoods, sp) do
                log(pdf(POMDPs.observation(up.model, a, sp), o))
            end
            child = count_successor(parent, a, sp)
            weight = mass + log(p) + likelihood
            masses[child] = belief_logadd(get(masses, child, -Inf), weight)
        end
    end
    belief = SysAdminBelief(up.model, masses)
    up.pending = nothing
    return belief
end

struct SysAdminBARPolicy <: POMDPs.Policy
    model::SysAdminPOMDP
    horizon::Int
    simulations::Int
    simulation_budget_mode::Symbol
    simulation_time_budget_seconds::Float64
    exploration::Float64
    epsilon::Float64
    training_counts::TrainingCounts
    rng::MersenneTwister
    updater::SysAdminUpdater

    function SysAdminBARPolicy(model::SysAdminPOMDP; horizon::Int=DEFAULT_HORIZON,
            simulations::Int=128, simulation_budget_mode::Symbol=:simulations,
            simulation_time_budget_seconds::Real=1.0, exploration::Real=sqrt(2),
            epsilon::Real=0.05, seed::Int=1, training_counts::TrainingCounts=TrainingCounts())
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
        0 < epsilon < 1 || throw(ArgumentError("epsilon must be in (0, 1)"))
        seed >= 0 || throw(ArgumentError("planner seed must be nonnegative"))
        all(c -> isfinite(c) && c >= 0, values(training_counts)) ||
            throw(ArgumentError("training counts must be finite and nonnegative"))
        return new(model, horizon, simulations, simulation_budget_mode, simulation_time_budget_seconds,
                   exploration, epsilon, copy(training_counts), MersenneTwister(seed),
                   SysAdminUpdater(model, nothing))
    end
end

POMDPs.updater(policy::SysAdminBARPolicy) = policy.updater
POMDPs.action(policy::SysAdminBARPolicy, belief::SysAdminBelief) = plan_action!(policy, belief).action

mutable struct ActionBranch
    visits::Int
    q::Float64
    rows::Dict{Hyperstate,SelectedRow}
end

mutable struct HistoryNode
    mass::Dict{Hyperstate,Float64}
    branches::Vector{ActionBranch}
    children::Dict{Tuple{Int,Int},HistoryNode}
    visits::Int
    value::Float64
end

HistoryNode(model, mass) = HistoryNode(mass,
    [ActionBranch(0, 0.0, Dict{Hyperstate,SelectedRow}()) for _ in POMDPs.actions(model)],
    Dict{Tuple{Int,Int},HistoryNode}(), 0, 0.0)

struct SearchCache{T}
    supports::Dict{Tuple{Int,Int},Vector{Int}}
    priors::Dict{Tuple{Int,Int},Vector{Float64}}
    regions::Dict{Tuple{Vararg{Float64}},BetaCDFRegion}
    profile::T
end

SearchCache(profile) = SearchCache(Dict{Tuple{Int,Int},Vector{Int}}(),
                                  Dict{Tuple{Int,Int},Vector{Float64}}(),
                                  Dict{Tuple{Vararg{Float64}},BetaCDFRegion}(), profile)

function transition_support(model, s, a)
    # Only structural support is shared with the real simulator.
    return sort!([sp for (sp, p) in weighted_iterator(POMDPs.transition(model, s, a)) if p > 0])
end

prior_row(counts, s, a, successors) =
    [PRIOR_COUNT + get(counts, (s, a, sp), 0.0) for sp in successors]

function row_successors(policy, cache, s, a)
    return get!(cache.supports, (s, a)) do
        transition_support(policy.model, s, a)
    end
end

function row_region(policy, cache, key, a, successors)
    counts = if isempty(policy.training_counts)
        fill(PRIOR_COUNT, length(successors))
    else
        prior = get!(cache.priors, (key.state, a)) do
            prior_row(policy.training_counts, key.state, a, successors)
        end
        copy(prior)
    end
    for (source, action, sp, increment) in key.increments
        if source == key.state && action == a
            counts[searchsortedfirst(successors, sp)] += increment
        end
    end
    return get!(cache.regions, Tuple(counts)) do
        @measure_component cache.profile :build_row BetaCDFRegion(counts; epsilon=policy.epsilon)
    end
end

include("bar_warmup.jl")

# Complete rows whose continuation costs have yet to be evaluated using a
# fixed feasible probability vector, as in the drone CDF solver.
function feasible_completion(region)
    width = region.upper .- region.lower
    slack = sum(width)
    slack == 0 && return copy(region.lower)
    fraction = clamp((1.0 - sum(region.lower)) / slack, 0.0, 1.0)
    return feasible_cdf_probabilities(region.lower .+ fraction .* width, region)
end

function minimizing_probabilities(region, costs, order)
    costs[first(order)] == costs[last(order)] && return feasible_completion(region)
    probabilities = copy(region.lower)
    remaining = 1.0 - sum(probabilities)
    for i in order
        remaining <= 0 && break
        increment = min(remaining, region.upper[i] - region.lower[i])
        probabilities[i] += increment
        remaining -= increment
    end
    return feasible_cdf_probabilities(probabilities, region)
end

function action_score!(policy, cache, node, a, branch)
    model = policy.model
    profile = cache.profile
    observations = POMDPs.observations(model)
    children = [get(node.children, (a, o), nothing) for o in observations]
    child_values = [isnothing(child) ? 0.0 : child.value for child in children]
    # Successor costs depend on the physical source, without the count snapshot.
    costs_by_source = Dict{Int,Tuple{Vector{Float64},Vector{Int}}}()
    minima = Dict{Tuple{Int,BetaCDFRegion},Vector{Float64}}()
    score = 0.0
    for (key, mass) in node.mass
        successors = row_successors(policy, cache, key.state, a)
        costs, order = get!(costs_by_source, key.state) do
            costs = map(successors) do sp
                reward = POMDPs.reward(model, key.state, a, sp)
                continuation = @measure_component profile :observation_value begin
                    likelihood = POMDPs.observation(model, a, sp)
                    sum(pdf(likelihood, o) * value for (o, value) in zip(observations, child_values))
                end
                reward + POMDPs.discount(model) * continuation
            end
            (costs, sortperm(costs))
        end
        region = row_region(policy, cache, key, a, successors)
        probabilities = get!(minima, (key.state, region)) do
            @measure_component profile :minimize_row minimizing_probabilities(region, costs, order)
        end
        branch.rows[key] = SelectedRow(successors, probabilities)
        score += mass * dot(probabilities, costs)
    end
    return score / sum(values(node.mass))
end

function backup!(policy, cache, node, indices=eachindex(node.branches))
    @measure_component cache.profile :backup begin
        for i in indices
            a = POMDPs.actions(policy.model)[i]
            branch = node.branches[i]
            branch.q = @measure_component cache.profile :action_score action_score!(policy, cache, node, a, branch)
        end
        node.value = maximum(branch.q for branch in node.branches)
    end
end

function sample_successor(policy, cache, key, a, rows)
    row = @measure_component cache.profile :row_lookup isnothing(rows) ? nothing : get(rows, key, nothing)
    if isnothing(row)
        successors = row_successors(policy, cache, key.state, a)
        region = row_region(policy, cache, key, a, successors)
        row = SelectedRow(successors, feasible_completion(region))
    end
    sp = @measure_component cache.profile :successor rand(policy.rng, SparseCat(row.successors, row.probabilities))
    return Hyperstate(sp, key.increments)
end

function rollout(policy, cache, key, remaining, selected_action, rows)
    total = 0.0
    weight = 1.0
    actions = POMDPs.actions(policy.model)
    for _ in 1:remaining
        a = @measure_component cache.profile :rollout_action rand(policy.rng, actions)
        selected_rows = a == selected_action ? rows : nothing
        child = @measure_component cache.profile :rollout_step sample_successor(policy, cache, key, a, selected_rows)
        @measure_component cache.profile :rollout_reward begin
            total += weight * POMDPs.reward(policy.model, key.state, a, child.state)
            weight *= POMDPs.discount(policy.model)
        end
        key = child
    end
    return total
end

function simulate!(policy, cache, node, key, remaining; root=false)
    profile = cache.profile
    i = @measure_component profile :ucb begin
        scores = [b.visits == 0 ? Inf : b.q + policy.exploration * sqrt(log1p(node.visits) / b.visits)
                  for b in node.branches]
        rand(policy.rng, findall(==(maximum(scores)), scores))
    end
    a = POMDPs.actions(policy.model)[i]
    branch = node.branches[i]
    if remaining > 1
        sp, o = @measure_component profile :tree_step begin
            sp = sample_successor(policy, cache, key, a, branch.rows)
            o = @measure_component profile :observation rand(policy.rng, POMDPs.observation(policy.model, a, sp.state))
            (sp, o)
        end
        child, expanded = @measure_component profile :tree_child begin
            child = get(node.children, (a, o), nothing)
            expanded = isnothing(child)
            if expanded
                child = HistoryNode(policy.model, Dict(sp => 1.0))
                node.children[(a, o)] = child
            else
                child.mass[sp] = get(child.mass, sp, 0.0) + 1.0
            end
            (child, expanded)
        end
        if expanded
            child.value = @measure_component profile :rollout rollout(policy, cache, sp, remaining - 1, a, branch.rows)
        else
            simulate!(policy, cache, child, sp, remaining - 1)
        end
    end
    @measure_component profile :tree_update begin
        node.visits += 1
        branch.visits += 1
    end
    # At a fixed root only the action that just gained a child can change value.
    if !root || node.visits == 1
        backup!(policy, cache, node)
    elseif remaining > 1
        backup!(policy, cache, node, (i,))
    end
    return nothing
end

"""Search from a POSysadmin belief and return the selected rows for its next update."""
function BARPOMCP.search(policy::SysAdminBARPolicy, belief::SysAdminBelief;
                        limit::Int=policy.horizon, profile=nothing, clock=time_ns)
    return @measure_component profile :search begin
        root, states, cumulative, cache = @measure_component profile :search_setup begin
            belief.model === policy.model || throw(ArgumentError("belief belongs to a different model"))
            1 <= limit <= policy.horizon || throw(ArgumentError("invalid search depth limit"))
            states = sort!(collect(keys(belief.logprobs)); by=key -> (key.state, key.increments))
            mass = Dict(key => exp(belief.logprobs[key]) for key in states)
            weights = cumsum([mass[key] for key in states])
            (HistoryNode(policy.model, mass), states, weights, SearchCache(profile))
        end

        function run_simulation!()
            key = @measure_component profile :root_sample begin
                total = last(cumulative)
                target = min(rand(policy.rng) * total, prevfloat(total))
                states[searchsortedlast(cumulative, target) + 1]
            end
            @measure_component profile :simulate simulate!(policy, cache, root, key, limit; root=true)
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

        i = @measure_component profile :root_action begin
            scores = [branch.q for branch in root.branches]
            rand(policy.rng, findall(==(maximum(scores)), scores))
        end
        action = POMDPs.actions(policy.model)[i]
        rows = @measure_component profile :filter_rows root.branches[i].rows
        (; action, rows, root, simulations_completed=root.visits, lookahead=limit)
    end
end

"""Search and prepare the belief updater before the selected action is executed."""
function plan_action!(policy::SysAdminBARPolicy, belief::SysAdminBelief;
                      limit::Int=policy.horizon, profile=nothing)
    decision = BARPOMCP.search(policy, belief; limit, profile)
    @measure_component profile :prepare_filter begin
        policy.updater.pending = PreparedRows(belief, decision.action, decision.rows)
    end
    return decision
end

end # module
