# Finite-horizon point-based value layers. The exact belief remains unchanged.

struct RobustPlanningError <: Exception
    kind::Symbol
    message::String
end
Base.showerror(io::IO, e::RobustPlanningError) = print(io, e.kind, ": ", e.message)

"""Numerical tolerances and explicit resource limits; exceeding a limit throws."""
# Base.@kwdef struct RobustPlannerOptions
#     gap_tolerance::Float64 = 1e-5
#     max_iterations::Int = 10_000
#     dual_step_scale::Float64 = 1.0  # Accepted for older configurations.
#     max_hypotheses::Int = 5000
#     max_supports::Int = 1000
#     max_cached_actions::Int = 6000
#     max_cached_rows::Int = 50_000
#     max_edges::Int = 50_000
#     max_total_edges::Int = 200_000
#     max_score_entries::Int = 2_000_000
#     max_saddle_columns::Int = 128  # Accepted for older configurations.
#     max_vectors::Int = 128
#     max_training_points::Int = 5000
# end

Base.@kwdef struct RobustPlannerOptions
    gap_tolerance::Float64 = 1e-5
    max_iterations::Int = Int(typemax(Cint))  # HiGHS accepts a C integer
    dual_step_scale::Float64 = 1.0
    max_hypotheses::Int = typemax(Int)
    max_supports::Int = typemax(Int)
    max_cached_actions::Int = typemax(Int)
    max_cached_rows::Int = typemax(Int)
    max_edges::Int = typemax(Int)
    max_total_edges::Int = typemax(Int)
    max_score_entries::Int = typemax(Int)
    max_saddle_columns::Int = typemax(Int)
    max_vectors::Int = typemax(Int)
    max_training_points::Int = typemax(Int)
end

"""An immutable alpha vector on one full-hyperstate support."""
struct RobustAlphaVector
    stage::Int
    support::Tuple
    coefficients::Tuple{Vararg{Float64}}
    action::Union{Nothing,Int}
end

const RobustContinuation = RobustAlphaVector  # Existing public type name.

struct PreparedRobustAction
    support::Tuple
    action::Int
    parents::Vector{AdaptiveState}
    ranges::Vector{UnitRange{Int}}
    row_sets::Vector{Union{Nothing,TransitionUncertainty}}
    children::Vector{BeliefHyperstate}
    rewards::Vector{Float64}
    log_likelihoods::Matrix{Float64}
    observations::Vector{DSObservation}
    next_supports::Vector{Tuple}
end

"""
Finite alpha-vector approximation of the paper's V_n(b), n=0,...,horizon.
`value(vf,b,n)` evaluates max_alpha sum_s b(s)*alpha(s), with V_N=0.
Each stage stores the union of winning alpha vectors at its training beliefs.
The horizon has a single zero vector on each support.

Select `uncertainty=:cdf` (default) or `:pdf`. PDF calibration restarts at `seed`
for each count row. The model, settings, and caches are read-only after creation.
`planning_particles=K` keeps the K most probable hyperstates in each hypothetical posterior.
"""
mutable struct RobustValueFunction
    pomdp::DroneSurveillancePOMDP
    horizon::Int
    epsilon::Float64
    n_samples::Int
    seed::Int
    uncertainty::Symbol
    planning_particles::Union{Nothing,Int}
    options::RobustPlannerOptions
    _signature::Tuple
    _families::Dict{Tuple{Int,Vector{BeliefHyperstate}},Vector{RobustAlphaVector}}
    _row_sets::Dict{Tuple{BeliefHyperstate,Int},TransitionUncertainty}
    _actions::Dict{Tuple{Tuple,Int,Bool},PreparedRobustAction}
    _child_supports::Dict{Tuple{ExactAdaptiveBelief,Int},Vector{Tuple}}
    _immediate::Dict{Tuple{BeliefHyperstate,Int},PrimalRowMinimum}
end

Base.show(io::IO, vf::RobustValueFunction) = print(io, "RobustValueFunction(horizon=",vf.horizon,
    ", uncertainty=",vf.uncertainty,", supports=",length(vf._families),", cached_rows=",length(vf._row_sets),", approximation=:finite_continuations)")
Base.show(io::IO, ::MIME"text/plain", vf::RobustValueFunction) = show(io,vf)
Base.show(io::IO, a::RobustAlphaVector) = print(io,"RobustAlphaVector(stage=",a.stage,
    ", hypotheses=",length(a.support),", action=",a.action,")")

planning_model_signature(p) = (p.size, p.region_A, p.region_B, p.initial_heading,
    Tuple(sort!(collect(Tuple.(p.obstacles)))), Tuple(p.camera.confusion), discount(p))

function RobustValueFunction(pomdp::DroneSurveillancePOMDP; horizon::Integer,
                              epsilon::Real, n_samples::Integer=K, seed::Integer=42,
                              uncertainty::Symbol=:cdf,
                              planning_particles::Union{Nothing,Integer}=nothing,
                              options::RobustPlannerOptions=RobustPlannerOptions())
    horizon >= 0 || throw(ArgumentError("planning horizon must be nonnegative"))
    seed >= 0 || throw(ArgumentError("calibration seed must be nonnegative"))
    planning_particles === nothing || 0 < planning_particles <= typemax(Int) ||
        throw(ArgumentError("planning_particles must be positive and fit in Int"))
    budget = planning_particles === nothing ? nothing : Int(planning_particles)
    check_uncertainty_method(uncertainty)
    isfinite(epsilon) && 0 < Float64(epsilon) < 1 || throw(ArgumentError("epsilon must be strictly between 0 and 1"))
    uncertainty == :pdf && check_hdr_settings(epsilon, n_samples)
    isfinite(discount(pomdp)) && 0 <= discount(pomdp) <= 1 ||
        throw(ArgumentError("planning discount must lie in [0,1]"))
    isfinite(options.gap_tolerance) && options.gap_tolerance > 0 ||
        throw(ArgumentError("gap_tolerance must be finite and positive"))
    isfinite(options.dual_step_scale) && 0 < options.dual_step_scale < 2 ||
        throw(ArgumentError("dual_step_scale must lie in (0,2)"))
    for field in (:max_iterations, :max_hypotheses, :max_supports, :max_cached_actions, :max_cached_rows,
                  :max_edges, :max_total_edges, :max_score_entries, :max_saddle_columns,
                  :max_vectors, :max_training_points)
        getfield(options, field) > 0 || throw(ArgumentError("$field must be positive"))
    end
    return RobustValueFunction(pomdp, Int(horizon), Float64(epsilon), Int(n_samples),
        Int(seed), uncertainty, budget, options,
        (planning_model_signature(pomdp),Int(horizon),Float64(epsilon),Int(n_samples),Int(seed),uncertainty,budget,options),
        Dict{Tuple{Int,Vector{BeliefHyperstate}},Vector{RobustAlphaVector}}(),
        Dict{Tuple{BeliefHyperstate,Int},TransitionUncertainty}(),
        Dict{Tuple{Tuple,Int,Bool},PreparedRobustAction}(),
        Dict{Tuple{ExactAdaptiveBelief,Int},Vector{Tuple}}(),
        Dict{Tuple{BeliefHyperstate,Int},PrimalRowMinimum}())
end

function check_planning_stage(vf, n)
    (planning_model_signature(vf.pomdp),vf.horizon,vf.epsilon,vf.n_samples,vf.seed,vf.uncertainty,
        vf.planning_particles,vf.options) == vf._signature ||
        throw(RobustPlanningError(:stale_model, "model or uncertainty settings changed; construct a new value function"))
    n isa Integer && 0 <= n <= vf.horizon || throw(ArgumentError("stage must lie in 0:horizon"))
    return nothing
end

planning_key_order(s::BeliefHyperstate) = (Tuple(s.config.quad)..., s.config.heading,
    mode_index(s.mode), Int(s.outcome), Tuple((count_key_order(first(p)), last(p)) for p in s.increments))
planning_support(keys) = Tuple(sort!(unique(collect(keys)); by=planning_key_order))

function planning_support(vf, b::ExactAdaptiveBelief)
    length(b) <= vf.options.max_hypotheses ||
        throw(RobustPlanningError(:resource, "belief exceeds max_hypotheses; no hypotheses were pruned"))
    for s in support(b)
        validate_belief_state(vf.pomdp, s)
    end
    return planning_support(keys(b._logprobs))
end

function planning_weights(b, states)
    weights = [exp(b._logprobs[s]) for s in states]
    return weights ./ sum(weights)
end

function support_belief(vf, states)
    masses = Dict(s => 0.0 for s in states)
    return ExactAdaptiveBelief(masses, Val(:logmass))
end

function planning_row_set!(vf, parent, action)
    !haskey(vf._row_sets,(parent,action)) && length(vf._row_sets) >= vf.options.max_cached_rows &&
        throw(RobustPlanningError(:resource,"max_cached_rows reached"))
    return get!(vf._row_sets, (parent, action)) do
        state = thaw_hyperstate(parent)
        if vf.uncertainty == :cdf
            return build_row_cdf(vf.pomdp, state, action; epsilon=vf.epsilon)
        end
        return build_row_hdr(vf.pomdp, state, action; epsilon=vf.epsilon,
                             n_samples=vf.n_samples, rng=MersenneTwister(vf.seed))
    end
end

function prepare_robust_action!(vf, states, action; need_observations::Bool=true)
    cache_key = (states, Int(action),need_observations)
    haskey(vf._actions, cache_key) && return vf._actions[cache_key]
    length(vf._actions) < vf.options.max_cached_actions ||
        throw(RobustPlanningError(:resource, "max_cached_actions reached"))
    action in actions(vf.pomdp, support_belief(vf, states)) ||
        throw(ArgumentError("action is unavailable for this belief support"))
    parents = AdaptiveState[thaw_hyperstate(s) for s in states]
    ranges = UnitRange{Int}[]
    row_sets = Union{Nothing,TransitionUncertainty}[]
    children = BeliefHyperstate[]
    rewards = Float64[]
    for (key, s) in zip(states, parents)
        first_index = length(children) + 1
        # Check the cost of support expansion before building row sets.
        successors = feasible_successors(vf.pomdp,s.config,s.mode,action)
        length(children) + length(successors) <= vf.options.max_edges ||
            throw(RobustPlanningError(:resource, "action expansion exceeds max_edges"))
        for (rp, mp) in successors
            counts = parameter_update_transition(vf.pomdp, s, action, rp, mp).val
            child = adaptive_state(vf.pomdp, rp, mp, counts)
            push!(children, freeze_hyperstate(child))
            push!(rewards, adaptive_reward(vf.pomdp, s, action, child))
        end
        push!(ranges, first_index:length(children))
    end
    sum(length(p.children) for p in values(vf._actions); init=0) + length(children) <= vf.options.max_total_edges ||
        throw(RobustPlanningError(:resource, "action caches exceed max_total_edges"))
    if need_observations
        # Structural support uses log likelihoods, including probabilities too small
        # for exp(logp) to be represented. Masks never discard such hypotheses.
        logs = [belief_camera_loglikelihood(vf.pomdp, s.config, s.outcome, o)
                for s in children, o in ALL_OBSERVATIONS]
        indices = [z for z in axes(logs, 2) if any(isfinite, view(logs, :, z))]
        observations = DSObservation[ALL_OBSERVATIONS[z] for z in indices]
        logs = logs[:, indices]
        # Many noisy camera observations have exactly the same structural support.
        # Sort/merge that set once, and fail on an oversized set immediately rather
        # than constructing the same large tuple for all 64 camera triples.
        support_masks = Dict{BitSet,Tuple}()
        next_supports = Tuple[]
        for z in axes(logs,2)
            mask = BitSet(e for e in eachindex(children) if isfinite(logs[e,z]))
            next = get!(support_masks,mask) do
                # Enforce the cap before sorting or constructing a potentially huge
                # tuple type, which itself can consume substantial compile time.
                unique_children = unique(BeliefHyperstate[children[e] for e in mask])
                length(unique_children) <= vf.options.max_hypotheses ||
                    throw(RobustPlanningError(:resource,
                        "successor support has $(length(unique_children)) hypotheses; max_hypotheses=$(vf.options.max_hypotheses); no pruning"))
                Tuple(sort!(unique_children;by=planning_key_order))
            end
            push!(next_supports,next)
        end
    else
        # V_N=0: the final decision needs only immediate rewards and row sets.
        observations = DSObservation[]
        logs = zeros(length(children),0)
        next_supports = Tuple[]
    end
    for (key,s) in zip(states,parents)
        push!(row_sets,is_terminal(s) ? nothing : planning_row_set!(vf,key,action))
    end
    prepared = PreparedRobustAction(states, Int(action), parents, ranges, row_sets,
                                   children, rewards, logs, observations, next_supports)
    vf._actions[cache_key] = prepared
    return prepared
end

function planner_immediate_minimum!(vf, parent::BeliefHyperstate, action)
    parent.outcome == ACTIVE_STATE || return nothing
    key = (parent, Int(action))
    return get!(vf._immediate, key) do
        set = planning_row_set!(vf, parent, action)
        source = thaw_hyperstate(parent)
        # At the final decision V_N=0. Rewards do not depend on destination
        # counts, so neither count-history children nor an action/observation
        # cache is needed. Reuse each row minimum across overlapping supports.
        coefficients = [adaptive_reward(vf.pomdp, source, action,
                            adaptive_state(vf.pomdp, rp, mp))
                        for (rp, mp) in set.successors]
        set isa DirichletHDR ? primal_hdr_reward_minimum(set, coefficients) : minimize_cdf_row(set, coefficients)
    end
end

function alpha_family(vf, states, n)
    if n == vf.horizon || all(s -> s.outcome != ACTIVE_STATE, states)
        return [RobustAlphaVector(n, states, Tuple(0.0 for _ in states), nothing)]
    end
    return get(vf._families, (Int(n), collect(BeliefHyperstate,states)), nothing)
end

"""Evaluate fitted alpha vectors, fitting from this belief if its support is new."""
function POMDPs.value(vf::RobustValueFunction, b::ExactAdaptiveBelief, n::Integer)
    check_planning_stage(vf,n)
    states = planning_support(vf,b)
    family = alpha_family(vf,states,n)
    if family === nothing
        return fit_value_function!(vf,b;stage=n).root_decision.value
    end
    weights = planning_weights(b,states)
    return maximum(dot(weights, collect(alpha.coefficients)) for alpha in family)
end

function most_probable_masses(masses, budget)
    length(masses) <= budget && return masses
    # Compare unnormalized log masses; all share the same normalization constant.
    retained = partialsort!(collect(keys(masses)),1:budget; lt=(a,b) ->
        masses[a] == masses[b] ? isless(planning_key_order(a),planning_key_order(b)) : masses[a] > masses[b])
    return Dict(s => masses[s] for s in retained)
end

"""BA-POMDP training posteriors for each possible observation of a prepared action."""
function bayesian_training_beliefs(pomdp, b, prepared; particles=nothing)
    # The prepared children already carry the count increment for their branch.
    log_prediction = Vector{Float64}(undef, length(prepared.children))
    for (i, parent) in enumerate(prepared.parents)
        edges = prepared.ranges[i]
        log_prior = b._logprobs[prepared.support[i]]
        if is_terminal(parent)
            log_prediction[only(edges)] = log_prior
        else
            row = posterior_predictive_row(pomdp, parent, prepared.action)
            log_prediction[edges] .= log_prior .+ log.(row.probabilities)
        end
    end

    return Iterators.map(eachindex(prepared.observations)) do z
        masses = Dict{BeliefHyperstate,Float64}()
        for (edge, child) in enumerate(prepared.children)
            log_likelihood = prepared.log_likelihoods[edge,z]
            log_likelihood == -Inf && continue
            mass = log_prediction[edge] + log_likelihood
            masses[child] = belief_logadd(get(masses, child, -Inf), mass)
        end
        retained = particles === nothing ? masses : most_probable_masses(masses,particles)
        return ExactAdaptiveBelief(retained, Val(:logmass))
    end
end

function planning_child_supports!(vf, b, prepared)
    vf.planning_particles === nothing && return prepared.next_supports
    return get!(vf._child_supports,(b,prepared.action)) do
        Tuple[planning_support(keys(child._logprobs)) for child in
              bayesian_training_beliefs(vf.pomdp,b,prepared;particles=vf.planning_particles)]
    end
end

"""
With `expand=true`, generate planning beliefs from each hypothesis's Dirichlet
posterior predictive row and condition on every structurally possible observation.
Fit value layers backward at these points using the configured robust action backups.
Resource limits raise errors rather than prune beliefs, horizons, or vectors.
An optional `belief_progress` callback receives progress for each generated layer.
"""
function fit_value_function!(vf::RobustValueFunction, initial::ExactAdaptiveBelief;
                             stage::Integer=0, expand::Bool=true, sweeps::Integer=1,
                             belief_progress=nothing)
    check_planning_stage(vf, stage)
    sweeps > 0 || throw(ArgumentError("sweeps must be positive"))
    points = Dict{Int,Vector{ExactAdaptiveBelief}}(Int(stage) => [initial])
    planning_support(vf,initial)
    # Belief dictionaries are immutable snapshots by contract. Compare their
    # contents directly: a tuple of every (state, weight) creates a new Julia
    # key type for each support size and can spend minutes compiling insertion
    # of a large hypothetical belief into this set.
    seen = Set{Tuple{Int,Dict{BeliefHyperstate,Float64}}}()
    push!(seen, (Int(stage), initial._logprobs))
    if expand
        max_depth = vf.horizon - 1
        for n in stage:max_depth-1
            depth = Int(n+1)
            parents = get(points, n, ExactAdaptiveBelief[])
            total_parents = length(parents)
            previous_total = length(seen)
            last_report = time_ns()
            if belief_progress !== nothing
                belief_progress((; status=:started, depth,max_depth, total_parents,
                    processed_parents=0, generated_beliefs=0))
            end
            for (i,b) in enumerate(parents)
                states = planning_support(vf,b)
                for a in actions(vf.pomdp,b)
                    prepared = prepare_robust_action!(vf,states,a)
                    child_supports = vf.planning_particles === nothing ? nothing : Tuple[]
                    for next in bayesian_training_beliefs(vf.pomdp,b,prepared;particles=vf.planning_particles)
                        child_supports === nothing || push!(child_supports,planning_support(keys(next._logprobs)))
                        signature = (depth,next._logprobs)
                        if !(signature in seen)
                            length(seen) < vf.options.max_training_points ||
                                throw(RobustPlanningError(:resource, "max_training_points reached"))
                            push!(seen,signature)
                            push!(get!(points,depth,ExactAdaptiveBelief[]),next)
                        end
                        if belief_progress !== nothing && time_ns()-last_report >= 10_000_000_000
                            belief_progress((; status=:running, depth,max_depth,total_parents,
                                processed_parents=i-1, generated_beliefs=length(seen)-previous_total))
                            last_report = time_ns()
                        end
                    end
                    if child_supports !== nothing
                        vf._child_supports[(b,a)] = child_supports
                    end
                end
            end
            if belief_progress !== nothing
                belief_progress((; status=:completed, depth,max_depth,total_parents,
                    processed_parents=total_parents, generated_beliefs=length(seen)-previous_total))
            end
        end
    end
    return fit_value_function!(vf, points; sweeps)
end

function fit_value_function!(vf::RobustValueFunction, points::AbstractDict; sweeps::Integer=1)
    check_planning_stage(vf,0)
    sweeps > 0 || throw(ArgumentError("sweeps must be positive"))
    all(bs -> bs isa AbstractVector && all(b -> b isa ExactAdaptiveBelief,bs), values(points)) ||
        throw(ArgumentError("planning points must map stages to vectors of ExactAdaptiveBeliefs"))
    sum(length(bs) for bs in values(points); init=0) <= vf.options.max_training_points ||
        throw(RobustPlanningError(:resource, "too many training points"))
    for n in keys(points)
        check_planning_stage(vf,n)
    end
    updates = 0
    stages = sort!([n for n in keys(points) if n < vf.horizon]; rev=true)
    root_stage = minimum((n for n in stages if !isempty(points[n])); init=vf.horizon)
    root = Ref{RobustDecision}()
    for sweep in 1:sweeps, n in stages
        # Preserve the root action diagnostics for the policy's real decision.
        capture_root = sweep == sweeps && n == root_stage
        stage_result = RobustPBVIBackup(vf,n,points[n];first_decision=capture_root ? root : nothing)
        updates += sum(length,values(stage_result.Gamma);init=0)
    end
    return (; value_function=vf, points=sum(length(bs) for bs in values(points); init=0),
             updates, sweeps=Int(sweeps), approximation=:finite_continuations,
             root_decision=isassigned(root) ? root[] : nothing)
end
