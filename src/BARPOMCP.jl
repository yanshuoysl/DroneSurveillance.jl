# Load alongside the existing simulator so both modules share the same model types.
if !isdefined(@__MODULE__, :DroneSurveillanceAdaptive)
    include("DroneSurveillanceAdaptive.jl")
end

module BARPOMCP

import ..DroneSurveillanceAdaptive as DS
import POMDPs
using Random
using LinearAlgebra: dot

export BARPolicy, BARUncertaintySet, search, simulate_bar_pomcp

const StateKey = DS.BeliefHyperstate
const Rows = Dict{StateKey,DS.SelectedTransitionRow}

const COMPONENTS = (
    (:search, "Search"),
    (:search_setup, "  Initialize belief sampler and tree"),
    (:root_sample, "  Sample root state"),
    (:simulate, "  Simulate from root"),
    (:ucb, "    Select tree action (UCB)"),
    (:tree_step, "    Step in tree"),
    (:tree_child, "    Find or expand child"),
    (:rollout, "    Rollout"),
    (:rollout_action, "      Sample rollout action"),
    (:rollout_step, "      Step in rollout"),
    (:rollout_reward, "      Accumulate rollout reward"),
    (:tree_update, "    Update visits and new leaf value"),
    (:backup, "    Robust backup"),
    (:action_score, "      Score action against belief"),
    (:observation_value, "      Compute observation-weighted continuation"),
    (:tree_reward, "    Compute tree return"),
    (:root_action, "  Choose final root action"),
    (:filter_rows, "  Collect transition rows for filter"),
    (:row_lookup, "Step detail: select transition row"),
    (:successor, "Step detail: sample and construct successor"),
    (:observation, "Step detail: sample observation"),
    (:build_row, "Transition detail: build CDF/HDR row (cache miss)"),
    (:minimize_row, "Transition detail: minimize row (cache miss)"),
    (:prepare_filter, "Validate and prepare real belief update"),
    (:exact_posterior, "Real belief update: exact posterior"),
    (:resampling, "Real belief update: particle resampling"),
)

mutable struct ComponentTimer
    calls::Int
    elapsed_ns::UInt64
end

component_timers() = NamedTuple{map(first, COMPONENTS)}(map(_ -> ComponentTimer(0, 0), COMPONENTS))

function component_report(timers)
    return [(; component, label, calls=timers[component].calls,
             wall_seconds=timers[component].elapsed_ns / 1e9)
            for (component, label) in COMPONENTS]
end

# A disabled timer performs no clock reads. Each block includes nested work.
macro measure_component(profile, component, expression)
    quote
        local active_profile = $(esc(profile))
        local started = active_profile === nothing ? UInt64(0) : time_ns()
        local measured_value = $(esc(expression))
        if active_profile !== nothing
            local elapsed = time_ns() - started
            local timer = active_profile[$(esc(component))]
            timer.calls += 1
            timer.elapsed_ns += elapsed
        end
        measured_value
    end
end

# Stay and execute yield at most two distinct continuation costs. Cache the
# minimizers for their two orderings and for a constant objective.
struct RowData
    set::DS.TransitionUncertainty
    poses::Vector{DS.DSState}
    minima::Dict{Int,DS.SelectedTransitionRow}
end

"""Product of the BAR-POMDP row regions indexed by augmented state and action.
The default CDF region has posterior coverage of at least 1 - epsilon per row.
Rows are evaluated lazily using the fixed settings of this decision.
"""
struct BARUncertaintySet
    model::DS.DroneSurveillancePOMDP
    method::Symbol
    epsilon::Float64
    hdr_samples::Int
    seed::Int
    rows::Dict{Tuple{StateKey,Int},RowData}
    cdf_regions::Dict{Tuple{Tuple{Vararg{Int}},Float64},DS.BetaCDFRegion}
end
BARUncertaintySet(model, method, epsilon, hdr_samples, seed, rows) =
    BARUncertaintySet(model, method, epsilon, hdr_samples, seed, rows, Dict())

# One full kernel in the product set. Only rows for the optimized action
# enter its backup objective. All other rows use a fixed feasible completion.
mutable struct ActionBranch
    visits::Int
    q::Float64
    set::BARUncertaintySet
    action::Int
    rows::Rows
end

mutable struct HistoryNode
    mass::Dict{StateKey,Float64}
    branches::Vector{ActionBranch}
    children::Dict{Tuple{Int,DS.DSObservation},HistoryNode}
    visits::Int
    value::Float64
end
HistoryNode(mass, set) = HistoryNode(mass, [ActionBranch(0, 0.0, set, a, Rows()) for a in 1:DS.N_ACTIONS],
    Dict{Tuple{Int,DS.DSObservation},HistoryNode}(), 0, 0.0)

struct BARUpdater{T} <: POMDPs.Updater
    exact::DS.ExactAdaptiveUpdater
    particles::Union{Nothing,Int}
    rng::MersenneTwister
    profile::T
end
BARUpdater(exact, particles, rng) = BARUpdater(exact, particles, rng, nothing)

function POMDPs.update(up::BARUpdater, b, a, o)
    if isnothing(up.particles)
        return @measure_component up.profile :exact_posterior POMDPs.update(up.exact, b, a, o)
    end
    pending = up.exact._pending
    isnothing(pending) && throw(ArgumentError("select an action before filtering"))
    posterior = @measure_component up.profile :exact_posterior DS.exact_belief_update(up.exact.pomdp, b, a, o, pending)
    retained = @measure_component up.profile :resampling DS.configuration_stratified_particles(posterior, up.particles; rng=up.rng)
    up.exact._pending = nothing
    return retained.belief
end

struct BARPolicy <: POMDPs.Policy
    model::DS.DroneSurveillancePOMDP
    simulations::Int
    simulation_budget_mode::Symbol
    simulation_time_budget_seconds::Float64
    horizon::Int
    exploration::Float64
    epsilon::Float64
    uncertainty::Symbol
    hdr_samples::Int
    seed::Int
    rng::MersenneTwister
    filter::BARUpdater{Nothing}
end

"""Replan from the observation belief at each decision. Set particles=nothing for exact real filtering."""
function BARPolicy(model; simulations::Int=256, horizon::Int=5, exploration::Real=sqrt(2),
                   epsilon::Real=0.05, uncertainty::Symbol=:cdf, hdr_samples::Int=512,
                   seed::Int=42, particles::Union{Nothing,Int}=128,
                   simulation_budget_mode::Symbol=:simulations, simulation_time_budget_seconds::Real=1.0)
    budget_seconds = Float64(simulation_time_budget_seconds)
    if simulation_budget_mode === :simulations
        simulations > 0 || throw(ArgumentError("simulations must be positive"))
    elseif simulation_budget_mode === :time_budget
        isfinite(budget_seconds) && budget_seconds > 0 ||
            throw(ArgumentError("simulation_time_budget_seconds must be finite and positive"))
    else
        throw(ArgumentError("simulation_budget_mode must be simulations or time_budget"))
    end
    horizon > 0 || throw(ArgumentError("horizon must be positive"))
    isfinite(exploration) && exploration >= 0 || throw(ArgumentError("invalid exploration constant"))
    0 < epsilon < 1 || throw(ArgumentError("epsilon must lie between zero and one"))
    seed >= 0 || throw(ArgumentError("seed must be nonnegative"))
    isnothing(particles) || particles > 0 || throw(ArgumentError("particles must be positive"))
    DS.check_uncertainty_method(uncertainty)
    uncertainty == :pdf && DS.check_hdr_settings(epsilon, hdr_samples)
    rng = MersenneTwister(seed)
    filter = BARUpdater(DS.ExactAdaptiveUpdater(model), particles, MersenneTwister(rand(rng,UInt)))
    return BARPolicy(model, simulations, simulation_budget_mode, budget_seconds, horizon,
                     exploration, epsilon, uncertainty, hdr_samples, seed, rng, filter)
end

BARUncertaintySet(policy::BARPolicy) = BARUncertaintySet(policy.model, policy.uncertainty,
    policy.epsilon, policy.hdr_samples, policy.seed, Dict())

struct RootActionBackup
    inputs::Vector{Tuple{StateKey,Float64,RowData}}
    orders::Vector{Union{Nothing,Int}}
end

struct SearchCache{T}
    cameras::Dict{DS.DSState,Vector{Float64}}
    root::Union{Nothing,HistoryNode}
    root_actions::Dict{Int,RootActionBackup}
    profile::T
end
SearchCache(root=nothing, profile=nothing) = SearchCache(Dict{DS.DSState,Vector{Float64}}(), root,
    Dict{Int,RootActionBackup}(), profile)

function rowdata(set::BARUncertaintySet, key, a, profile=nothing)
    return get!(set.rows, (key, a)) do
        @measure_component profile :build_row begin
            s = DS.thaw_hyperstate(key)
            region = if set.method == :cdf
                DS.build_row_cdf(set.model, s, a; epsilon=set.epsilon, region_cache=set.cdf_regions)
            else
                DS.build_row_hdr(set.model, s, a; epsilon=set.epsilon,
                                 n_samples=set.hdr_samples, rng=MersenneTwister(set.seed))
            end
            RowData(region, first.(region.successors), Dict())
        end
    end
end

function cost_order(costs)
    all(==(first(costs)), costs) && return 0
    return first(costs) == minimum(costs) ? -1 : 1
end

function minimizing_row(data, costs, order=cost_order(costs), profile=nothing)
    return get!(data.minima, order) do
        @measure_component profile :minimize_row begin
            # Scaling to unit spread keeps the HDR solve accurate for nearly tied costs.
            objective = Float64.(costs .> minimum(costs))
            result = data.set isa DS.CDFTransitionRegion ? DS.minimize_cdf_row(data.set,objective) :
                                                           DS.minimize_hdr_row(data.set,objective)
            DS.SelectedTransitionRow(result.theta, data.set)
        end
    end
end

function selected_row(model::ActionBranch, key, a, profile=nothing)
    if a == model.action && haskey(model.rows, key)
        return model.rows[key]
    end
    data = rowdata(model.set, key, a, profile)
    return minimizing_row(data, zeros(length(data.poses)), 0, profile)
end

# During search, every successor inherits the sampled count snapshot.
successor_key(sp::DS.AdaptiveState, key::StateKey) =
    StateKey(sp.config, sp.mode, key.increments, sp.outcome)

function step(policy, s, a, model, key=DS.freeze_hyperstate(s), profile=nothing)
    row = @measure_component profile :row_lookup selected_row(model, key, a, profile)
    sp = @measure_component profile :successor begin
        i = rand(policy.rng, DS.Distributions.Categorical(collect(row.theta)))
        config, mode = row.successors[i]
        DS.adaptive_state(policy.model, config, mode, s.counts)
    end
    observation = @measure_component profile :observation rand(policy.rng, POMDPs.observation(policy.model, a, sp))
    return sp, observation
end

# The simulator and learned transition support use the same canonical unsafe
# configuration for both boundary crossings and obstacle collisions.
function entry_reward(pomdp, pose::DS.DSState)
    pose == DS.UNSAFE_CONFIG && return -1.0
    return pose.quad == pomdp.region_B ? 1.0 : 0.0
end

transition_reward(pomdp, s, _, sp) =
    DS.is_terminal(s) ? 0.0 : entry_reward(pomdp, sp.config)

function rollout(policy, s, depth, limit, model, key=DS.freeze_hyperstate(s), profile=nothing)
    total = 0.0
    while depth < limit && !DS.is_terminal(s)
        a = @measure_component profile :rollout_action rand(policy.rng, POMDPs.actions(policy.model))
        sp, _ = @measure_component profile :rollout_step step(policy, s, a, model, key, profile)
        @measure_component profile :rollout_reward begin
            total += transition_reward(policy.model, s, a, sp)
        end
        s = sp
        key = successor_key(sp, key)
        depth += 1
    end
    return total
end

function action_score!(policy, cache, node, a, inputs, root_orders)
    profile = cache.profile
    branch = node.branches[a]
    children = [get(node.children, (a,o), nothing) for o in DS.CAMERA_OBSERVATIONS]
    values_by_pose = Dict{DS.DSState,Float64}()
    score = 0.0
    for (i, (key, mass, data)) in enumerate(inputs)
        costs = map(data.poses) do pose
            get!(values_by_pose, pose) do
                # Terminal entry has a state-specific reward and zero
                # continuation. Goal and collision share an observation.
                DS.configuration_terminal(policy.model, pose) && return entry_reward(policy.model, pose)
                @measure_component profile :observation_value begin
                    probabilities = get!(cache.cameras, pose) do
                        POMDPs.observation(policy.model, a, pose).probs
                    end
                    sum((isnothing(child) ? 0.0 : p * child.value)
                        for (p,child) in zip(probabilities, children))
                end
            end
        end
        order = cost_order(costs)
        row = minimizing_row(data, costs, order, profile)
        # The worst-case row depends on the order of the stay and execute
        # values. The score still uses their current magnitudes.
        if root_orders === nothing || root_orders[i] != order
            branch.rows[key] = row
            root_orders === nothing || (root_orders[i] = order)
        end
        score += mass * dot(row.theta, costs)
    end
    return score
end

function backup!(policy, cache, node, actions=eachindex(node.branches))
    profile = cache.profile
    return @measure_component profile :backup begin
        total = sum(values(node.mass))
        for a in actions
            branch = node.branches[a]
            inputs = ((key, mass, rowdata(branch.set, key, a, profile)) for (key, mass) in node.mass
                      if key.outcome == DS.ACTIVE_STATE)
            score = @measure_component profile :action_score if node === cache.root
                # The root belief is fixed for this search. Retain the same
                # iteration order and reuse the resolved row data and weights.
                cached = get!(cache.root_actions, a) do
                    fixed = collect(inputs)
                    RootActionBackup(fixed, Vector{Union{Nothing,Int}}(nothing, length(fixed)))
                end
                action_score!(policy, cache, node, a, cached.inputs, cached.orders)
            else
                action_score!(policy, cache, node, a, inputs, nothing)
            end
            branch.q = score / total
        end
        node.value = maximum(b.q for b in node.branches)
    end
end

function simulate!(policy, cache, node, s, depth, limit, state_key=DS.freeze_hyperstate(s))
    (DS.is_terminal(s) || depth >= limit) && return 0.0
    profile = cache.profile
    a = @measure_component profile :ucb begin
        scores = [b.visits == 0 ? Inf : b.q + policy.exploration * sqrt(log1p(node.visits)/b.visits)
                  for b in node.branches]
        rand(policy.rng, findall(==(maximum(scores)), scores))
    end
    model = node.branches[a]
    sp, o = @measure_component profile :tree_step step(policy, s, a, model, state_key, profile)
    child, key, expanded = @measure_component profile :tree_child begin
        key = successor_key(sp, state_key)
        child = get(node.children, (a,o), nothing)
        expanded = isnothing(child)
        if expanded
            child = HistoryNode(Dict(key => 1.0), model.set)
            node.children[(a,o)] = child
        else
            child.mass[key] = get(child.mass, key, 0.0) + 1
        end
        (child, key, expanded)
    end
    g = if expanded
        @measure_component profile :rollout rollout(policy, sp, depth+1, limit, model, key, profile)
    else
        simulate!(policy, cache, child, sp, depth+1, limit, key)
    end
    @measure_component profile :tree_update begin
        expanded && (child.value = g)
        node.visits += 1
        node.branches[a].visits += 1
    end
    if depth == 0 && node.visits > 1
        # The root belief stays fixed. Only the selected action's child
        # can change in this simulation. Descendant beliefs can also change.
        backup!(policy, cache, node, (a,))
    else
        backup!(policy, cache, node)
    end
    return @measure_component profile :tree_reward (transition_reward(policy.model, s, a, sp) + g)
end

"""
Build a fresh tree and return its root, greedy action, filter-ready selected rows,
and count of completed simulations. In time-budget mode, check elapsed simulation
time after each complete trajectory.
The root retains all input belief weights. Descendants use empirical frequencies of
simulated hyperstates arriving at that action/observation history. A new leaf
uses a uniform-action rollout under the model selected for its parent action.
Each simulated trajectory carries its sampled counts through all transitions.
The return is the sum of transition rewards. Goal entry earns +1, unsafe entry
earns -1, and other transitions earn zero. Terminal and unexpanded histories
have zero continuation value. Pass BARUncertaintySet(policy) as a third argument
to supply the row regions.
"""
function search(policy::BARPolicy, b::DS.ExactAdaptiveBelief,
                set::BARUncertaintySet=BARUncertaintySet(policy); limit::Int=policy.horizon,
                profile=nothing, clock=time_ns)
    states, root, distribution, cache = @measure_component profile :search_setup begin
        set.model === policy.model || throw(ArgumentError("uncertainty set belongs to a different model"))
        1 <= limit <= policy.horizon || throw(ArgumentError("invalid search depth limit"))
        isempty(POMDPs.actions(policy.model,b)) && throw(ArgumentError("terminal belief has no action"))
        states = sort!(collect(keys(b._logprobs)); by=DS.planning_key_order)
        weights = DS.planning_weights(b, states)
        root = HistoryNode(Dict(zip(states, weights)), set)
        distribution = DS.Distributions.Categorical(weights)
        (states, root, distribution, SearchCache(root, profile))
    end
    function run_simulation!()
        key, s = @measure_component profile :root_sample begin
            key = states[rand(policy.rng, distribution)]
            (key, DS.thaw_hyperstate(key))
        end
        @measure_component profile :simulate simulate!(policy, cache, root, s, 0, limit, key)
    end
    if policy.simulation_budget_mode === :simulations
        for _ in 1:policy.simulations
            run_simulation!()
        end
        simulations_completed = policy.simulations
    else
        started_at = clock()
        simulations_completed = 0
        elapsed_seconds = 0.0
        while elapsed_seconds < policy.simulation_time_budget_seconds
            run_simulation!()
            simulations_completed += 1
            elapsed_seconds = (clock() - started_at) / 1e9
        end
    end
    a = @measure_component profile :root_action begin
        qs = [b.q for b in root.branches]
        rand(policy.rng, findall(==(maximum(qs)), qs))
    end
    model = root.branches[a]
    rows = @measure_component profile :filter_rows Dict(DS.thaw_hyperstate(k) => selected_row(model, k, a, profile)
                                                       for k in states if k.outcome == DS.ACTIVE_STATE)
    return (; action=a, root, rows, simulations_completed)
end

function prepare_search!(policy, belief, limit, profile=nothing)
    result = @measure_component profile :search search(policy, belief; limit, profile)
    @measure_component profile :prepare_filter DS.prepare_belief_update!(policy.filter.exact, belief, result.action, result.rows)
    return result
end
POMDPs.action(p::BARPolicy, b::DS.ExactAdaptiveBelief) = prepare_search!(p,b,p.horizon).action
POMDPs.updater(p::BARPolicy) = p.filter

mutable struct EpisodePolicy{T} <: POMDPs.Policy
    policy::BARPolicy
    remaining::Int
    decision::Union{Nothing,NamedTuple}
    profile::T
    simulations_completed::Int
end
function POMDPs.action(p::EpisodePolicy, b::DS.ExactAdaptiveBelief)
    lookahead = min(p.remaining, p.policy.horizon)
    result = prepare_search!(p.policy, b, lookahead, p.profile)
    action_results = [(; action, value=branch.q, visits=branch.visits)
                      for (action, branch) in enumerate(result.root.branches)]
    p.decision = (; stage=0, lookahead, value=result.root.branches[result.action].q,
        selection_gap=nothing, selected_rows=p.policy.filter.exact._pending, action_results)
    p.simulations_completed += result.simulations_completed
    p.remaining -= 1
    return result.action
end

function DS.episode_planning_record(p::EpisodePolicy, steps)
    return (; decision=p.decision, episode_stage=steps, lookahead=p.decision.lookahead,
             mode=:bar_pomcp, fit=nothing)
end

"""Run the existing physical simulator with separate fault, observation, and planner RNGs."""
function simulate_bar_pomcp(policy::BARPolicy; H::Int=30, N_f::Int=2, seed::Int=42,
                            fault_steps=nothing, fault_actions=nothing,
                            initial_state=DS.initial_adaptive_state(policy.model),
                            initial_belief=DS.ExactAdaptiveBelief(policy.model),
                            logger=nothing, reward_io=nothing, profile_components::Bool=false)
    master = MersenneTwister(seed)
    schedule_rng, fault_rng, observation_rng = (MersenneTwister(rand(master,UInt)) for _ in 1:3)
    env = DS.HiddenFaultEnvironment(H,N_f; fault_steps,fault_actions,initial_mode=initial_state.mode,
                                    schedule_rng,fault_rng)
    if logger !== nothing
        particles = policy.filter.particles
        DS.episode_event(logger, :configuration; seed, N_f, episode_horizon=H,
            planning_mode=:bar_pomcp, planning_lookahead=policy.horizon,
            simulations=policy.simulations, policy.simulation_budget_mode, policy.simulation_time_budget_seconds,
            planner_seed=policy.seed,
            uncertainty=policy.uncertainty, epsilon=policy.epsilon, exploration=policy.exploration,
            hdr_samples=policy.uncertainty == :pdf ? policy.hdr_samples : nothing,
            rewards=(; collision=-1.0, ordinary=0.0, goal=1.0),
            filtering=particles === nothing ? :exact_selected_model : :configuration_stratified_particles,
            particle_count=particles, map=DS.episode_map_record(policy.model))
    end
    profile = profile_components ? component_timers() : nothing
    filter = policy.filter
    updater = profile === nothing ? filter : BARUpdater(filter.exact, filter.particles, filter.rng, profile)
    episode_policy = EpisodePolicy(policy, H, nothing, profile, 0)
    result = DS.simulate_adaptive(policy.model, episode_policy, updater,
        initial_belief; H, environment=env, initial_state, rng=observation_rng, logger, reward_io,
        planner_name="BAR-POMCP", reward_function=transition_reward)
    timing = profile === nothing ? result.timing : (; result.timing..., components=component_report(profile))
    return (; result..., timing, episode_policy.simulations_completed)
end

end # module
