using Test
using POMDPs
using TOML

include(joinpath(@__DIR__, "run_bar_pomcp.jl"))
using .POSysadminBARExperiment: BARPOMCP, POSysadmin, POSysadminBARPOMCP, run_trial, run_bar_pomcp_experiment
using .POSysadmin: SysAdminPOMDP
using .POSysadminBARPOMCP: SysAdminBARPolicy, plan_action!, BetaCDFRegion, fit_warmup_counts

function initial_belief(policy)
    return initialize_belief(updater(policy), initialstate(policy.model))
end

# Enumerate the vertices of the bounded simplex independently of the planner.
# All but one coordinate must lie on a bound at each vertex.
function vertex_minimum(region, costs)
    k = length(costs)
    best = Inf
    for free in eachindex(costs)
        fixed = [i for i in eachindex(costs) if i != free]
        for mask in 0:((1 << (k - 1)) - 1)
            probabilities = copy(region.lower)
            for (bit, i) in enumerate(fixed)
                if !iszero(mask & (1 << (bit - 1)))
                    probabilities[i] = region.upper[i]
                end
            end
            probabilities[free] = 1.0 - sum(probabilities[fixed])
            region.lower[free] - 1e-12 <= probabilities[free] <= region.upper[free] + 1e-12 || continue
            best = min(best, sum(probabilities .* costs))
        end
    end
    return best
end

@testset "Beta-CDF backup and exact count update" begin
    model = SysAdminPOMDP(1, :independent)
    policy = SysAdminBARPolicy(model; horizon=1, simulations=4)
    up = updater(policy)
    b = initial_belief(policy)
    key = only(keys(b.logprobs))
    @test_throws ArgumentError update(up, b, 0, 1)

    decision = plan_action!(policy, b)
    bounds = BetaCDFRegion([2.0, 2.0]; epsilon=policy.epsilon)
    @test decision.action == 0
    @test decision.root.branches[1].q ≈ bounds.lower[2]
    @test decision.root.branches[2].q ≈ bounds.lower[2] - 1
    @test decision.rows[key].probabilities in bounds
    @test_throws ArgumentError update(up, b, 1, 1)
    @test_throws BoundsError update(up, b, 0, 2)

    posterior = update(up, b, 0, 1)
    row = decision.rows[key]
    expected = [p * pdf(observation(model, 0, sp), 1) for (sp, p) in zip(row.successors, row.probabilities)]
    expected ./= sum(expected)
    @test length(posterior) == 2
    for (child, logp) in posterior.logprobs
        @test exp(logp) ≈ expected[child.state + 1]
        @test child.increments == ((1, 0, child.state, 1),)
    end
    @test isempty(key.increments)
    @test_throws ArgumentError update(up, b, 0, 1)

    next = BARPOMCP.search(policy, posterior)
    failed = only(child for child in keys(posterior.logprobs) if child.state == 0)
    working = only(child for child in keys(posterior.logprobs) if child.state == 1)
    ping = next.root.branches[1]
    @test ping.rows[failed].successors == [0]
    @test ping.rows[failed].probabilities == [1.0]
    learned = BetaCDFRegion([2.0, 3.0]; epsilon=policy.epsilon)
    @test ping.rows[working].probabilities[2] ≈ learned.lower[2]

    selected = action(policy, posterior)
    @test selected == 0
    second_posterior = update(up, posterior, selected, 1)
    @test any(h -> h.increments == ((1, 0, 1, 2),), keys(second_posterior.logprobs))
    @test sum(exp, values(second_posterior.logprobs)) ≈ 1
end

@testset "Discounted continuation and frozen tree counts" begin
    model = SysAdminPOMDP(2, :linear; discount=0.65)
    policy = SysAdminBARPolicy(model; horizon=2, simulations=48, seed=16)
    b = initial_belief(policy)
    key = only(keys(b.logprobs))
    result = BARPOMCP.search(policy, b)
    root = result.root
    @test result.simulations_completed == sum(branch.visits for branch in root.branches) == 48
    @test !isempty(root.children)
    @test all(child.increments == key.increments for node in values(root.children) for child in keys(node.mass))
    for (a, branch) in zip(actions(model), root.branches)
        row = branch.rows[key]
        costs = map(row.successors) do sp
            continuation = sum(observations(model)) do o
                child = get(root.children, (a, o), nothing)
                value = isnothing(child) ? 0.0 : child.value
                return pdf(observation(model, a, sp), o) * value
            end
            return reward(model, key.state, a, sp) + discount(model) * continuation
        end
        bounds = BetaCDFRegion(fill(2.0, length(costs)); epsilon=policy.epsilon)
        @test branch.q ≈ vertex_minimum(bounds, costs)
        @test row.probabilities in bounds
    end
    @test root.branches[actionindex(model, result.action)].q == root.value
end

@testset "Simulation budgets" begin
    model = SysAdminPOMDP(1, :linear)
    fixed = SysAdminBARPolicy(model; simulations=3, horizon=2)
    timed = SysAdminBARPolicy(model; simulation_budget_mode=:time_budget, horizon=2)
    ticks = UInt[0, 200_000_000, 400_000_000, 1_000_000_000]
    count_result = BARPOMCP.search(fixed, initial_belief(fixed); clock=() -> error("unexpected clock read"))
    timed_result = BARPOMCP.search(timed, initial_belief(timed); clock=() -> popfirst!(ticks))
    @test isempty(ticks)
    @test timed_result.simulations_completed == count_result.simulations_completed == 3
    @test timed_result.action == count_result.action
    @test [b.q for b in timed_result.root.branches] == [b.q for b in count_result.root.branches]
end

@testset "Warm-up smoothing and initialization" begin
    model = SysAdminPOMDP(1, :independent)
    trajectory = [(0, 0), (1, 1)]
    counts = fit_warmup_counts(model, [trajectory])
    paths = [0.25 * pdf(observation(model, 0, s1), 0) * pdf(observation(model, 1, s2), 1)
             for s1 in states(model), s2 in states(model)]
    paths ./= sum(paths)
    @test sum(values(counts)) ≈ 2.0
    for s1 in states(model)
        @test counts[(1, 0, s1)] ≈ sum(@view paths[s1 + 1, :])
        for s2 in states(model)
            @test counts[(s1, 1, s2)] ≈ paths[s1 + 1, s2 + 1]
        end
    end
    repeat_counts = fit_warmup_counts(model, [trajectory, trajectory])
    @test sum(values(repeat_counts)) ≈ 4.0
    @test all(pdf(transition(model, s, a), sp) > 0 for (s, a, sp) in keys(repeat_counts))

    baseline = SysAdminBARPolicy(model; horizon=1, simulations=4)
    empty_warmup = SysAdminBARPolicy(model; horizon=1, simulations=4,
                                    training_counts=fit_warmup_counts(model, []))
    cold = BARPOMCP.search(baseline, initial_belief(baseline))
    empty_replay = BARPOMCP.search(empty_warmup, initial_belief(empty_warmup))
    @test cold.action == empty_replay.action
    @test [b.q for b in cold.root.branches] == [b.q for b in empty_replay.root.branches]

    warm = SysAdminBARPolicy(model; horizon=1, simulations=4, training_counts=counts)
    belief = initial_belief(warm)
    key = only(keys(belief.logprobs))
    @test key.state == 1 && isempty(key.increments)
    region = BetaCDFRegion([2 + counts[(1, 0, sp)] for sp in states(model)]; epsilon=warm.epsilon)
    decision = plan_action!(warm, belief)
    @test decision.root.branches[1].q ≈ region.lower[2]
    posterior = update(updater(warm), belief, decision.action, 1)
    next = BARPOMCP.search(warm, posterior)
    still_working = only(h for h in keys(posterior.logprobs) if h.state == 1)
    updated = BetaCDFRegion(region.phi .+ [0, 1]; epsilon=warm.epsilon)
    @test next.root.branches[1].rows[still_working].probabilities[2] ≈ updated.lower[2]
end

@testset "Seeded POSysadmin runner" begin
    for topology in (:independent, :linear)
        model = SysAdminPOMDP(3, topology)
        log = IOBuffer()
        settings = (; steps=4, simulation_seed=12, planner_seed=3, planning=(; simulations=8))
        result = run_trial(model; settings..., log, profile_components=true)
        replay = run_trial(model; settings...)
        @test result.steps == 4
        @test result.simulations_completed == 32
        @test result.total_reward == replay.total_reward
        @test result.discounted_reward == replay.discounted_reward
        @test any(timer -> timer.component == :exact_posterior && timer.calls == 4, result.timing.components)
        events = split(String(take!(log)), '\n'; keepempty=false)
        steps = filter(line -> startswith(line, "{\"event\":\"step\""), events)
        @test length(steps) == 4
        @test [parse(Int, match(r"\"lookahead\":(\d+)", line)[1]) for line in steps] == [4, 3, 2, 1]
        rewards = [parse(Float64, match(r"\"reward\":(-?\d+(?:\.\d+)?)", line)[1]) for line in steps]
        cumulative = [parse(Float64, match(r"\"cumulative_reward\":(-?\d+(?:\.\d+)?)", line)[1]) for line in steps]
        @test cumulative == cumsum(rewards)
        @test result.total_reward == last(cumulative)
        @test result.discounted_reward ≈ sum(discount(model)^(i - 1) * r for (i, r) in enumerate(rewards))
    end
    mktempdir() do directory
        path = joinpath(directory, "fixture.toml")
        open(path, "w") do io
            TOML.print(io, Dict("model" => Dict("machines" => 1, "topology" => "independent"),
                "experiment" => Dict("trials" => 2, "steps" => 2, "output_directory" => "output"),
                "planning" => Dict("simulations" => 4)))
        end
        output = run_bar_pomcp_experiment(path; io=devnull)
        episode_header, episode_lines... = readlines(output.episodes_path)
        @test length(episode_lines) == 2
        episodes = [Dict(zip(split(episode_header, ','), split(line, ','))) for line in episode_lines]
        episode_seconds = [parse(Float64, episode["planning_seconds"]) for episode in episodes]
        steps = [parse(Int, episode["steps"]) for episode in episodes]
        for (episode, seconds, decisions) in zip(episodes, episode_seconds, steps)
            @test parse(Float64, episode["planning_seconds_per_step"]) ≈ seconds / decisions
        end
        summary_header, summary_line = readlines(output.summary_path)
        summary = Dict(zip(split(summary_header, ','), split(summary_line, ',')))
        @test summary["trials"] == "2"
        @test parse(Float64, summary["mean_planning_seconds_per_step"]) ≈ sum(episode_seconds) / sum(steps)
        @test isfile(joinpath(output.directory, "trial_0002", "timing.json"))
        @test length(readlines(joinpath(output.directory, "trial_0002", "episode.jsonl"))) == 4
    end
end
