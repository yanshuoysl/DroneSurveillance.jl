import JuMP
import HiGHS

# Return a feasible point on the segment from the Dirichlet mode to a target.
# Along this segment the log density decreases monotonically.
function feasible_hdr_point(hdr, target)
    exponents = hdr.distribution.alpha .- 1
    mode = exponents ./ sum(exponents)
    row_checked_probabilities(hdr, mode) ||
        throw(RobustPlanningError(:numerical, "Dirichlet mode lies outside the supplied HDR"))
    row_checked_probabilities(hdr, target) && return target
    low, high = 0.0, 1.0
    point = mode
    for _ in 1:55
        mid = (low + high) / 2
        candidate = (1-mid) .* mode .+ mid .* target
        if row_checked_probabilities(hdr, candidate)
            point = candidate
            low = mid
        else
            high = mid
        end
    end
    return point
end

# Immediate rewards have at most two levels (stay and execute). For any
# total mass in a reward group, density is maximized by splitting that mass
# proportionally to alpha-1. The optimum is on this one-dimensional segment.
function primal_hdr_reward_minimum(hdr, rewards)
    exponents = hdr.distribution.alpha .- 1
    cheap = rewards .== minimum(rewards)
    mode = exponents ./ sum(exponents)
    if all(cheap)
        return PrimalRowMinimum(mode,first(rewards),first(rewards))
    end
    length(unique(rewards)) == 2 || throw(ArgumentError("expected stay/execute rewards"))
    target = exponents .* cheap
    target ./= sum(target)
    point = feasible_hdr_point(hdr,target)
    value = dot(point,rewards)
    # The log-density tangent bounds the maximum feasible mass of the cheap
    # group. Its gradient is constant within either group at this radial point.
    gradient = exponents ./ point
    expensive = maximum(gradient[.!cheap])
    slope = expensive - maximum(gradient[cheap])
    lower = minimum(rewards)
    if slope > 0
        slack = Distributions.logpdf(hdr.distribution,point) - log(hdr.tau)
        # Use the largest gradient per group for a conservative upper bound.
        upper_mass = (expensive - dot(gradient,point) + slack)/slope
        lower = maximum(rewards) - (maximum(rewards)-minimum(rewards))*clamp(upper_mass,0,1)
    end
    return PrimalRowMinimum(point,value,min(lower,value) - 64eps(Float64)*maximum(abs,rewards))
end

"""Minimize over the supplied CDF bounds or a primal outer approximation of the PDF region."""
function solve_primal_action(vf, b, prepared, n, weights, scores)
    model = JuMP.Model(HiGHS.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_optimizer_attribute(model, "solver", "simplex")
    JuMP.set_optimizer_attribute(model, "simplex_strategy", 4) # primal simplex
    JuMP.set_optimizer_attribute(model, "simplex_iteration_limit", vf.options.max_iterations)
    JuMP.set_optimizer_attribute(model, "primal_feasibility_tolerance", 1e-9)
    JuMP.set_optimizer_attribute(model, "dual_feasibility_tolerance", 1e-9)
    JuMP.set_optimizer_attribute(model, "small_matrix_value", 1e-12)

    lower = ones(length(prepared.children))
    upper = copy(lower)
    edge_weights = similar(lower)
    for (i, range) in enumerate(prepared.ranges)
        set = prepared.row_sets[i]
        if set isa CDFTransitionRegion
            lower[range] = set.region.lower
            upper[range] = set.region.upper
        elseif set isa DirichletHDR
            lower[range] .= 0.0
        end
        edge_weights[range] .= weights[i]
    end
    edges = eachindex(lower)
    gamma = discount(vf.pomdp)
    JuMP.@variable(model, lower[e] <= theta[e in edges] <= upper[e])
    JuMP.@constraint(model, [i in eachindex(prepared.ranges)],
        sum(theta[e] for e in prepared.ranges[i]) == 1)
    JuMP.@expression(model, mass[e in edges], edge_weights[e] * theta[e])
    JuMP.@variable(model, future[z in eachindex(scores)])
    JuMP.@constraint(model, [z in eachindex(scores), j in axes(scores[z],2)],
        future[z] >= sum((gamma * scores[z][e,j]) * mass[e] for e in edges))
    JuMP.@objective(model, Min, sum(prepared.rewards[e] * mass[e] for e in edges) + sum(future))
    for iteration in 1:vf.options.max_iterations
        JuMP.optimize!(model)
        status = JuMP.termination_status(model)
        status == JuMP.MOI.OPTIMAL && JuMP.primal_status(model) == JuMP.MOI.FEASIBLE_POINT ||
            throw(RobustPlanningError(:convergence, "action $(prepared.action) LP returned $status"))
        # At the LP optimum the relaxation objective bounds the constrained minimum.
        bound = JuMP.objective_value(model)
        probabilities = JuMP.value.(theta)
        rows = Vector{Vector{Float64}}()
        cuts = Tuple{UnitRange{Int},Vector{Float64},Float64}[]
        for (set,range) in zip(prepared.row_sets,prepared.ranges)
            if set === nothing
                push!(rows,[1.0])
            elseif set isa CDFTransitionRegion
                push!(rows,feasible_cdf_probabilities(probabilities[range],set.region))
            else
                target = clamp.(probabilities[range], 0.0, 1.0)
                target ./= sum(target)
                point = feasible_hdr_point(set, target)
                push!(rows,point)
                if point !== target
                    # Concavity: log f(x) <= log f(p) + grad(log f(p))⋅(x-p).
                    # Every feasible x must have this tangent >= log(tau).
                    gradient = (set.distribution.alpha .- 1) ./ point
                    rhs = log(set.tau) - Distributions.logpdf(set.distribution,point) + dot(gradient,point)
                    scale = maximum(gradient)
                    push!(cuts, (range,gradient ./ scale,rhs/scale))
                end
            end
        end
        result = finish_action_backup(vf,b,prepared,n,rows,scores,bound,
            iteration,vf.options.gap_tolerance/2)
        result === nothing || return result
        isempty(cuts) && throw(RobustPlanningError(:convergence, "action objective gap exceeds tolerance"))
        for (range,gradient,rhs) in cuts
            JuMP.@constraint(model, sum(g * theta[e] for (g,e) in zip(gradient,range)) >= rhs)
        end
    end
    throw(RobustPlanningError(:convergence,"PDF action $(prepared.action) exceeded the primal cut limit"))
end
