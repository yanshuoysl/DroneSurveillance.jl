module CDFUncertainty

using Distributions: Beta, cquantile, quantile

export BetaCDFRegion

"""
    BetaCDFRegion(phi; epsilon)

Intersect the probability simplex with equal-tailed marginal Beta intervals.
For a row of length `k > 1`, each tail gets probability `epsilon / (2k)`.
The union bound gives joint posterior mass of at least `1 - epsilon` under
`Dirichlet(phi)`. A one-coordinate row is the singleton `(1,)`.

The bounds follow the input order. Treat the stored vectors as read-only.
"""
struct BetaCDFRegion
    phi::Vector{Float64}
    epsilon::Float64
    lower::Vector{Float64}
    upper::Vector{Float64}

    function BetaCDFRegion(phi::AbstractVector{<:Real}; epsilon::Real)
        counts = collect(Float64, phi)
        k = length(counts)
        k > 0 && all(x -> isfinite(x) && x > 0, counts) && isfinite(sum(counts)) ||
            throw(ArgumentError("Dirichlet parameters must be nonempty, positive, and finite with a finite sum"))
        eps64 = Float64(epsilon)
        0 < eps64 < 1 || throw(ArgumentError("epsilon must be strictly between zero and one"))
        k == 1 && return new(counts, eps64, [1.0], [1.0])

        q = eps64 / (2k)
        q > 0 || throw(ArgumentError("the per-tail probability underflows"))
        lower = zeros(k)
        upper = zeros(k)
        for i in eachindex(counts)
            # Sum the other counts directly to avoid cancellation in a skewed row.
            other = sum(counts[j] for j in eachindex(counts) if j != i)
            marginal = Beta(counts[i], other)
            lower[i] = quantile(marginal, q)
            upper[i] = cquantile(marginal, q)
            0 <= lower[i] < upper[i] <= 1 ||
                throw(ArgumentError("could not resolve valid Beta bounds for coordinate $i"))
        end
        sum(lower) <= 1 <= sum(upper) ||
            throw(ArgumentError("the computed bounds do not intersect the probability simplex"))
        return new(counts, eps64, lower, upper)
    end
end

function Base.contains(region::BetaCDFRegion, theta::AbstractVector{<:Real})
    length(theta) == length(region.lower) || return false
    return all(lo <= p <= hi for (p, lo, hi) in zip(theta, region.lower, region.upper)) &&
           isapprox(sum(theta), 1.0)
end

Base.in(theta::AbstractVector{<:Real}, region::BetaCDFRegion) = contains(region, theta)

end
