# Paper layout (time index n, terminal layer N):
# V_n(b) = max_a min_Theta sum_s b(s) [r_Theta(s,a)
#                 + gamma * sum_(t,z) p_Theta(t,z|s,a) V_(n+1)(b')].
# r_Theta=sum_t T_Theta*R(s,a,t); p_Theta=T_Theta*O. The same Theta is
# used in both terms and for every observation, before the real observation.

struct RobustActionBackup
    action::Int
    stage::Int
    value::Float64
    lower_bound::Float64
    upper_bound::Float64
    gap::Float64
    current_reward::Float64
    expected_future_value::Float64
    selected_rows::BeliefTransitionRows
    alpha_vector::RobustAlphaVector
    iterations::Int
    status::Symbol
end

# Preserve access through the original public result field.
Base.getproperty(result::RobustActionBackup, name::Symbol) =
    getfield(result, name === :continuation ? :alpha_vector : name)
Base.propertynames(::RobustActionBackup, private::Bool=false) =
    (fieldnames(RobustActionBackup)..., :continuation)

struct RobustDecision
    action::Union{Nothing,Int}
    stage::Int
    value::Float64
    lower_bound::Float64
    upper_bound::Float64
    selection_gap::Float64
    selected_rows::Union{Nothing,BeliefTransitionRows}
    action_results::Vector{RobustActionBackup}
    status::Symbol
end

Base.show(io::IO, r::RobustActionBackup) = print(io,"RobustActionBackup(action=",r.action,
    ", stage=",r.stage,", bounds=(",r.lower_bound,", ",r.upper_bound,"), gap=",r.gap,
    ", iterations=",r.iterations,")")
Base.show(io::IO, d::RobustDecision) = print(io,"RobustDecision(action=",d.action,
    ", stage=",d.stage,", value=",d.value,", selection_gap=",d.selection_gap,", status=",d.status,")")
Base.show(io::IO, ::MIME"text/plain", r::RobustActionBackup) = show(io,r)
Base.show(io::IO, ::MIME"text/plain", d::RobustDecision) = show(io,d)

function alpha_scores(vf, prepared, n, child_supports)
    families = [alpha_family(vf,states,n+1) for states in child_supports]
    any(isnothing,families) && throw(RobustPlanningError(:unfitted,"missing next-stage alpha vectors for this support"))
    entries = sum(length(prepared.children) * length(family) for family in families; init=0)
    entries <= vf.options.max_score_entries ||
        throw(RobustPlanningError(:resource, "backup exceeds max_score_entries"))
    scores = Matrix{Float64}[]
    for (z, family) in enumerate(families)
        positions = Dict(s => j for (j,s) in enumerate(child_supports[z]))
        matrix = zeros(length(prepared.children), length(family))
        for e in eachindex(prepared.children)
            isfinite(prepared.log_likelihoods[e,z]) || continue
            # Omitted particles receive zero future value. Rewards and row
            # constraints are still evaluated on every original transition.
            j = get(positions,prepared.children[e],0)
            j == 0 && continue
            probability = exp(prepared.log_likelihoods[e,z])
            for k in eachindex(family)
                matrix[e,k] = probability * family[k].coefficients[j]
            end
        end
        push!(scores, matrix)
    end
    return scores
end

function planning_edge_mass(prepared, weights, theta)
    mass = zeros(length(prepared.children))
    for i in eachindex(weights)
        mass[prepared.ranges[i]] .= weights[i] .* theta[i]
    end
    return mass
end

function finish_action_backup(vf, b, prepared, n, theta, scores, lower_bound,
                              iterations, tolerance)
    rows = Dict{AdaptiveState,SelectedTransitionRow}()
    normalized = Vector{Float64}[]
    for i in eachindex(prepared.parents)
        set = prepared.row_sets[i]
        if set === nothing
            push!(normalized, [1.0])
        else
            selected = SelectedTransitionRow(theta[i], set)
            rows[prepared.parents[i]] = selected
            push!(normalized, collect(selected.theta))
        end
    end
    selected_rows = BeliefTransitionRows(vf.pomdp, b, prepared.action, rows)
    weights = planning_weights(b, prepared.support)
    mass = planning_edge_mass(prepared, weights, normalized)
    gamma = discount(vf.pomdp)
    edge_values = copy(prepared.rewards)
    future_value = 0.0
    for matrix in scores
        # Each column contains O(z|s',a) times one next-stage alpha vector.
        observation_values = transpose(matrix) * mass
        j = argmax(observation_values)
        future_value += observation_values[j]
        edge_values .+= gamma .* view(matrix, :, j)
    end
    coefficients = [dot(normalized[i], view(edge_values, edges))
                    for (i, edges) in enumerate(prepared.ranges)]
    q = dot(weights, coefficients)
    reward = dot(mass, prepared.rewards)
    isapprox(q, reward + gamma*future_value; atol=tolerance, rtol=1e-12) ||
        throw(RobustPlanningError(:numerical, "alpha value differs from the primal action objective"))
    q >= lower_bound - tolerance ||
        throw(RobustPlanningError(:numerical, "action objective below solver bound"))
    gap = max(0.0, q - lower_bound)
    gap <= tolerance || return nothing
    alpha = RobustAlphaVector(Int(n), prepared.support, Tuple(coefficients), prepared.action)
    return RobustActionBackup(prepared.action, Int(n), q, min(q,lower_bound),
        q, gap, reward, future_value, selected_rows, alpha, iterations, :converged)
end

"""
    backup_action(pomdp, belief, action, n, value_function)

Solve the robust inner minimum for one action with fixed next-stage alpha vectors.
CDF solves the box-constrained LP. PDF refines a primal LP relaxation of the HDR.

Bounds apply to the specified finite alpha-vector approximation and row sets. The returned
`value` is the belief-weighted primal alpha vector; `selected_rows` is the feasible primal assignment.
Count increments occur in latent child construction only, never in the parents.
Hypothetical observations do not prepare or consume the real belief updater.
"""
function backup_action(pomdp::DroneSurveillancePOMDP, b::ExactAdaptiveBelief,
                       action::Integer, n::Integer, vf::RobustValueFunction; fit_missing=true)
    pomdp === vf.pomdp || throw(ArgumentError("value function belongs to a different model"))
    check_planning_stage(vf,n)
    n < vf.horizon || throw(ArgumentError("no action backup at the terminal horizon"))
    states = planning_support(vf,b)
    require_belief_action(pomdp,b,action)
    all(s -> s.outcome != ACTIVE_STATE, states) &&
        throw(ArgumentError("terminal-only beliefs have no action backup"))
    final_layer = n == vf.horizon-1
    weights = planning_weights(b,states)
    if final_layer
        # Gamma at the horizon is {0}. Only the row's immediate reward is needed.
        rows = Dict{AdaptiveState,SelectedTransitionRow}()
        coefficients = zeros(length(states))
        lower_coefficients = zeros(length(states))
        for (i, parent) in enumerate(states)
            result = planner_immediate_minimum!(vf, parent, action)
            result === nothing && continue
            set = planning_row_set!(vf,parent,action)
            rows[thaw_hyperstate(parent)] = SelectedTransitionRow(result.theta,set)
            coefficients[i] = result.value
            lower_coefficients[i] = result.objective_lower_bound
        end
        q = dot(weights, coefficients)
        lower = min(q, dot(weights, lower_coefficients))
        gap = q-lower
        gap <= vf.options.gap_tolerance/2 || throw(RobustPlanningError(:convergence,"one-step row gap is too large"))
        selected = BeliefTransitionRows(pomdp,b,action,rows)
        alpha = RobustAlphaVector(Int(n),states,Tuple(coefficients),Int(action))
        return RobustActionBackup(Int(action),Int(n),q,lower,q,gap,
            q,0.0,selected,alpha,1,:converged)
    end
    prepared = prepare_robust_action!(vf,states,action)
    child_supports = planning_child_supports!(vf,b,prepared)
    if fit_missing && any(states -> alpha_family(vf,states,n+1) === nothing,child_supports)
        root = fit_value_function!(vf,b;stage=n).root_decision
        return only(filter(result -> result.action == action,root.action_results))
    end
    scores = alpha_scores(vf,prepared,n,child_supports)
    return solve_primal_action(vf, b, prepared, n, weights, scores)
end

"""Compare all six actions and return the action with the largest alpha value.
Selection gaps concern the same finite alpha-vector approximation as the action
backups. Horizon and terminal decisions return action=nothing and value zero.
With tied_action_rdn=true, sample uniformly among numerical maxima using rng;
otherwise retain the first action in ID order. Unique maxima consume no RNG.
"""
function robust_decision(pomdp::DroneSurveillancePOMDP, b::ExactAdaptiveBelief,
                         n::Integer, vf::RobustValueFunction;
                         tied_action_rdn::Bool=false,rng::AbstractRNG=Random.default_rng(),fit_missing=true)
    pomdp === vf.pomdp || throw(ArgumentError("value function belongs to a different model"))
    check_planning_stage(vf,n)
    states = planning_support(vf,b)
    if n == vf.horizon || all(s -> s.outcome != ACTIVE_STATE, states)
        return RobustDecision(nothing,Int(n),0.0,0.0,0.0,0.0,nothing,
            RobustActionBackup[],n == vf.horizon ? :horizon : :terminal)
    end
    available = actions(pomdp,b)
    if fit_missing && n < vf.horizon-1
        for a in available
            prepared = prepare_robust_action!(vf,states,a)
            child_supports = planning_child_supports!(vf,b,prepared)
            if any(s -> alpha_family(vf,s,n+1) === nothing,child_supports)
                fitted = fit_value_function!(vf,b;stage=n).root_decision
                return select_robust_action(fitted.action_results,n,vf;tied_action_rdn,rng)
            end
        end
    end
    results = RobustActionBackup[backup_action(pomdp,b,a,n,vf;fit_missing=false) for a in available]
    isempty(results) && throw(RobustPlanningError(:actions,"no action is available throughout the belief support"))
    return select_robust_action(results, n, vf; tied_action_rdn, rng)
end

function select_robust_action(results, n, vf; tied_action_rdn=false, rng=Random.default_rng())
    best = maximum(r.value for r in results)
    tie_tolerance = min(vf.options.gap_tolerance/2,64eps()*max(1.0,abs(best)))
    tied = filter(r -> r.value >= best-tie_tolerance,results)
    winner = tied_action_rdn && length(tied) > 1 ? rand(rng,tied) : results[argmax(r.value for r in results)]
    upper = maximum(r.upper_bound for r in results)
    gap = max(0.0,upper-winner.lower_bound)
    gap <= vf.options.gap_tolerance ||
        throw(RobustPlanningError(:selection,"action comparison gap is too large: $gap"))
    return RobustDecision(winner.action,Int(n),winner.value,winner.lower_bound,
                          upper,gap,winner.selected_rows,results,:converged)
end

"""
    RobustPBVIBackup(vf, n, beliefs)

Algorithm 2. Read the next-stage alpha families and row sets through `vf`.
Return the new stage families by support, all action values and minimizing
rows by (belief, action). The fitter may capture the root decision for execution.
"""
function RobustPBVIBackup(vf::RobustValueFunction, n::Integer, beliefs; first_decision=nothing)
    check_planning_stage(vf,n)
    n < vf.horizon || throw(ArgumentError("terminal layer has no backup"))
    Gamma = Dict{Vector{BeliefHyperstate},Vector{RobustAlphaVector}}()
    q = Dict{Tuple{ExactAdaptiveBelief,Int},Float64}()
    T_star = Dict{Tuple{ExactAdaptiveBelief,Int},BeliefTransitionRows}()
    for b in beliefs
        decision = robust_decision(vf.pomdp,b,n,vf;fit_missing=false)
        if first_decision !== nothing && !isassigned(first_decision)
            first_decision[] = decision
        end
        decision.action === nothing && continue
        for result in decision.action_results
            q[b,result.action] = result.value
            T_star[b,result.action] = result.selected_rows
            result.action == decision.action || continue
            alpha = result.alpha_vector
            family = get!(Gamma,collect(BeliefHyperstate,alpha.support)) do
                RobustAlphaVector[]
            end
            any(v -> v.coefficients == alpha.coefficients,family) && continue
            length(family) < vf.options.max_vectors ||
                throw(RobustPlanningError(:resource,"stage exceeds max_vectors"))
            push!(family,alpha)
        end
    end
    # Publish the completed stage only after all its beliefs succeed.
    previous = [key for key in keys(vf._families) if first(key) == n]
    length(vf._families)-length(previous)+length(Gamma) <= vf.options.max_supports ||
        throw(RobustPlanningError(:resource,"stage exceeds max_supports"))
    for key in previous
        delete!(vf._families,key)
    end
    for (support,family) in Gamma
        vf._families[(n,support)] = family
    end
    return (; Gamma,q,T_star)
end

"""Prepare the converged decision's model before executing its real action."""
function prepare_decision!(updater::ExactAdaptiveUpdater, b::ExactAdaptiveBelief,
                           decision::RobustDecision)
    decision.status == :converged && decision.action !== nothing ||
        throw(ArgumentError("cannot prepare a horizon/terminal decision"))
    prepare_belief_update!(updater,b,decision.action,decision.selected_rows)
    return updater
end
