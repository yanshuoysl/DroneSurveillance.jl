"""
Fit approximate Dirichlet counts from trajectories of (action, observation)
pairs. Each episode starts from the model's initial distribution. Its row
means are held fixed while smoothing, then the expected counts are added once.
"""
function fit_warmup_counts(model::SysAdminPOMDP, trajectories)
    counts = TrainingCounts()
    isempty(trajectories) && return counts
    states = POMDPs.states(model)
    initial = [pdf(POMDPs.initialstate(model), s) for s in states]
    destinations = [transition_support(model, s, a) .+ 1
                    for s in states, a in POMDPs.actions(model)]
    for trajectory in trajectories
        add_warmup_counts!(counts, model, initial, destinations, trajectory)
    end
    return counts
end

function add_warmup_counts!(counts, model, initial, destinations, trajectory)
    states = POMDPs.states(model)
    # Store the transition means used by the forward pass for use in smoothing.
    means = Dict{Int,Vector{Vector{Float64}}}()
    filtered = [initial]
    predictions = Vector{Float64}[]
    for (a, o) in trajectory
        ai = POMDPs.actionindex(model, a)
        POMDPs.obsindex(model, o)
        rows = get!(means, ai) do
            map(enumerate(states)) do (si, s)
                row = prior_row(counts, s, a, destinations[si, ai] .- 1)
                return row ./ sum(row)
            end
        end
        previous = last(filtered)
        prediction = zeros(length(states))
        for si in eachindex(previous), (spi, p) in zip(destinations[si, ai], rows[si])
            prediction[spi] += previous[si] * p
        end
        posterior = [prediction[spi] * pdf(POMDPs.observation(model, a, sp), o)
                     for (spi, sp) in enumerate(states)]
        push!(predictions, prediction)
        push!(filtered, posterior ./ sum(posterior))
    end

    # P(s | s', history) is proportional to the filtered mass times the
    # transition mean. Weight it by the smoothed mass at s' to count s -> s'.
    smoothed = last(filtered)
    for t in reverse(eachindex(trajectory))
        a, _ = trajectory[t]
        ai = POMDPs.actionindex(model, a)
        previous = zeros(length(states))
        prediction = predictions[t]
        ratio = [p > 0 ? mass / p : 0.0 for (mass, p) in zip(smoothed, prediction)]
        for (si, s) in enumerate(states)
            for (spi, p) in zip(destinations[si, ai], means[ai][si])
                mass = filtered[t][si] * p * ratio[spi]
                mass > 0 || continue
                key = (s, a, states[spi])
                counts[key] = get(counts, key, 0.0) + mass
                previous[si] += mass
            end
        end
        smoothed = previous
    end
    return counts
end
