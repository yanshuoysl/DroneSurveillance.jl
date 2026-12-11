"""A Beta-CDF region over an ordered, complete model transition row."""
struct CDFTransitionRegion
    region::BetaCDFRegion
    successors::Vector{Tuple{DSState,FaultMode}}
end

const TransitionUncertainty = Union{DirichletHDR,CDFTransitionRegion}

function check_uncertainty_method(method)
    method in (:pdf, :cdf) || throw(ArgumentError("uncertainty must be :pdf or :cdf"))
    return method
end

function build_row_cdf(pomdp::DroneSurveillancePOMDP, s::AdaptiveState,
                       action::Integer; epsilon::Real, region_cache=nothing)
    source = support_source(pomdp, s.config, s.mode, action)
    s.outcome == source.outcome ||
        throw(ArgumentError("source outcome is inconsistent with its configuration"))
    is_terminal(source) && throw(ArgumentError("CDF construction requires an active source"))
    successors = feasible_successors(pomdp, s.config, s.mode, action)
    counts = count_row(pomdp, s.counts, s.config, s.mode, action, successors)
    region = if region_cache === nothing
        BetaCDFRegion(counts; epsilon)
    else
        # The numeric bounds depend on the ordered counts and epsilon.
        # Successor identities still belong to this particular row.
        get!(region_cache, (Tuple(counts), Float64(epsilon))) do
            BetaCDFRegion(counts; epsilon)
        end
    end
    return CDFTransitionRegion(region, successors)
end

Base.contains(set::CDFTransitionRegion, theta::AbstractVector{<:Real}) = theta in set.region
Base.in(theta::AbstractVector{<:Real}, set::CDFTransitionRegion) = contains(set, theta)

function checked_cdf_probabilities(theta, lower, upper)
    length(theta) == length(lower) == length(upper) ||
        throw(ArgumentError("CDF row needs one probability per feasible successor"))
    all(lo <= p <= hi for (p,lo,hi) in zip(theta,lower,upper)) ||
        throw(ArgumentError("transition probabilities are outside their CDF bounds"))
    isapprox(sum(theta), 1.0; atol=1e-12, rtol=1e-12) ||
        throw(ArgumentError("transition probabilities must sum to 1"))
    # Rescaling a probability on a bound could move it out of the region.
    return collect(Float64, theta)
end

function feasible_cdf_probabilities(theta, region::BetaCDFRegion; atol=1e-8)
    lower, upper = region.lower, region.upper
    all(lo-atol <= p <= hi+atol for (p,lo,hi) in zip(theta,lower,upper)) &&
        isapprox(sum(theta), 1.0; atol, rtol=0) ||
        throw(RobustPlanningError(:numerical, "LP returned an infeasible CDF row"))
    probabilities = clamp.(theta, lower, upper)
    residual = 1.0 - sum(probabilities)
    for i in eachindex(probabilities)
        previous = probabilities[i]
        probabilities[i] = clamp(previous + residual, lower[i], upper[i])
        residual -= probabilities[i] - previous
        abs(residual) <= eps(Float64) && break
    end
    return checked_cdf_probabilities(probabilities, lower, upper)
end

function training_row(set::CDFTransitionRegion)
    return training_row(set.region)
end

function training_row(region::BetaCDFRegion)
    width = region.upper .- region.lower
    slack = sum(width)
    slack == 0 && return copy(region.lower)
    fraction = clamp((1.0 - sum(region.lower)) / slack, 0.0, 1.0)
    return feasible_cdf_probabilities(region.lower .+ fraction .* width, region)
end

struct PrimalRowMinimum
    theta::Vector{Float64}
    value::Float64
    objective_lower_bound::Float64
end

"""Solve the bounded-simplex row LP and evaluate its scalar dual bound."""
function minimize_cdf_row(set::CDFTransitionRegion, costs)
    return minimize_cdf_row(set.region, costs)
end

function minimize_cdf_row(region::BetaCDFRegion, costs)
    lower, upper = region.lower, region.upper
    length(costs) == length(lower) && all(isfinite, costs) ||
        throw(ArgumentError("expected one finite cost per CDF probability"))
    if all(==(first(costs)), costs)
        return PrimalRowMinimum(training_row(region), first(costs), first(costs))
    end
    theta = copy(lower)
    remaining = 1.0 - sum(theta)
    pivot = minimum(costs)
    for i in sortperm(costs)
        remaining <= 0 && break
        allocation = min(remaining, upper[i] - lower[i])
        theta[i] += allocation
        remaining -= allocation
        pivot = costs[i]
    end
    theta = feasible_cdf_probabilities(theta, region)
    # Minimizing the Lagrangian over the box gives a lower bound for any pivot.
    dual = pivot + sum(min((v-pivot)*lo, (v-pivot)*hi) for (v,lo,hi) in zip(costs,lower,upper))
    value = dot(costs, theta)
    roundoff = 8eps(Float64) * length(costs) * max(1.0, maximum(abs, costs))
    return PrimalRowMinimum(theta, value, min(value, dual) - roundoff)
end
