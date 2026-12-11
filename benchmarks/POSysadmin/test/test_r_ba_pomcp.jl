using Test
using POMDPs
using Random: MersenneTwister
using TOML

include(joinpath(@__DIR__, "run_r_ba_pomcp.jl"))
using .POSysadminRBAExperiment: SysAdminPOMDP, POSysadminRBAPOMCP, run_trial,
    run_r_ba_pomcp_experiment
using .POSysadminRBAExperiment.POSysadminRBAPOMCP: SysAdminRBAPolicy, search

const RBA = POSysadminRBAPOMCP

@testset "Nominal transition and observation priors" begin
    for topology in (:independent, :linear)
        model = SysAdminPOMDP(3, topology)
        prior = RBA.SysAdminPrior(model)
        for s in states(model), a in actions(model)
            row = RBA.transition_prior(prior, s, a)
            nominal = transition(model, s, a)
            @test Dict(row.successors .=> row.counts) ==
                Dict(sp => 10_000 * pdf(nominal, sp) for sp in states(model) if pdf(nominal, sp) > 0)
            @test sum(row.counts) ≈ 10_000
            sensor = observation(model, a, s)
            @test RBA.observation_prior(prior, a, s) == (10_000 * pdf(sensor, 0), 10_000 * pdf(sensor, 1))
        end
    end
end

@testset "Rejection posterior and real count updates" begin
    model = SysAdminPOMDP(1, :independent)
    policy = SysAdminRBAPolicy(model; particles=10_000)
    up = updater(policy)
    prior = initialize_belief(up, initialstate(model))
    @test all(p -> p.state == 1, prior.particles)
    @test_throws BoundsError update(up, prior, 2, 0)
    @test_throws BoundsError update(up, prior, 0, 2)

    # A failed reading may be a breakdown or a sensor error. Check both states.
    posterior = update(up, prior, 0, 0)
    p_failed = (1 - 0.975) * 0.95 / ((1 - 0.975) * 0.95 + 0.975 * 0.05)
    @test length(posterior) == length(prior)
    @test count(p -> p.state == 0, posterior.particles) / length(posterior) ≈ p_failed atol=0.02
    @test all(p -> p.transitions == Dict((1, 0, p.state) => 1), posterior.particles)
    @test all(p -> p.observations == Dict((0, p.state, 0) => 1), posterior.particles)
    @test all(p -> isempty(p.transitions) && isempty(p.observations), prior.particles)

    # With one failed machine, pinging has a single feasible successor.
    failed = RBA.BAParticleBelief(model, [RBA.BAParticle(0)])
    small_up = updater(SysAdminRBAPolicy(model; particles=8))
    first_update = update(small_up, failed, 0, 0)
    second_update = update(small_up, first_update, 0, 1)
    @test all(p -> p.transitions == Dict((0, 0, 0) => 2), second_update.particles)
    @test all(p -> p.observations == Dict((0, 0, 0) => 1, (0, 0, 1) => 1), second_update.particles)
    @test all(p -> p.transitions == Dict((0, 0, 0) => 1), first_update.particles)

    learned = first(second_update.particles)
    @test RBA.transition_counts(RBA.transition_prior(small_up.prior, 0, 0), learned, 0, 0) == [10_002.0]
    @test RBA.observation_counts(small_up.prior, learned, 0, 0) == RBA.observation_prior(small_up.prior, 0, 0) .+ 1
end

@testset "Trajectory-local model and discounted tree backup" begin
    model = SysAdminPOMDP(1, :linear; discount=0.6)
    prior = RBA.SysAdminPrior(model)
    particle = RBA.updated_particle(RBA.BAParticle(1), 0, 1, 1)
    state = particle.state
    rng = MersenneTwister(21)
    root_model = RBA.RootModel(particle)
    RBA.sampled_step(rng, prior, root_model, state, 0)
    transition_row = root_model.transitions[(state, 0)]
    observation_key = only(keys(root_model.observations))
    sensor_probability = root_model.observations[observation_key]
    for _ in 1:10
        RBA.sampled_step(rng, prior, root_model, state, 0)
    end
    @test root_model.transitions[(state, 0)] === transition_row
    @test root_model.observations[observation_key] == sensor_probability

    fresh_model = RBA.RootModel(particle)
    @test isempty(fresh_model.transitions) && isempty(fresh_model.observations)
    RBA.sampled_step(rng, prior, fresh_model, state, 0)
    @test pdf(fresh_model.transitions[(state, 0)], 1) != pdf(transition_row, 1)

    discount_factor = discount(model)
    node = RBA.HistoryNode(model)
    reference_rng = MersenneTwister(29)
    reference_model = RBA.RootModel(particle)
    i = RBA.ucb_index(reference_rng, node, sqrt(2))
    a = actions(model)[i]
    sp, o = RBA.sampled_step(reference_rng, prior, reference_model, state, a)
    rollout_action = rand(reference_rng, actions(model))
    spp, _ = RBA.sampled_step(reference_rng, prior, reference_model, sp, rollout_action)
    expected = reward(model, state, a, sp) + discount_factor * reward(model, sp, rollout_action, spp)
    actual_model = RBA.RootModel(particle)
    actual = RBA.traverse!(MersenneTwister(29), prior, actual_model, node, state, 2, sqrt(2), discount_factor)
    @test actual ≈ expected
    @test node.visits == node.branches[i].visits == 1
    @test node.branches[i].q ≈ expected
    @test haskey(node.children, (a, o))
    @test actual_model.observations == reference_model.observations
    @test keys(actual_model.transitions) == keys(reference_model.transitions)
    @test particle.transitions == Dict((1, 0, 1) => 1)
    @test particle.observations == Dict((0, 1, 1) => 1)
end

@testset "Simulation budgets and seeded runs" begin
    model = SysAdminPOMDP(1, :linear)
    fixed = SysAdminRBAPolicy(model; horizon=2, simulations=3)
    timed = SysAdminRBAPolicy(model; horizon=2, simulation_budget_mode=:time_budget)
    b = initialize_belief(updater(fixed), initialstate(model))
    ticks = UInt[0, 200_000_000, 400_000_000, 1_000_000_000]
    a = search(fixed, b; clock=() -> error("unexpected clock read"))
    t = search(timed, b; clock=() -> popfirst!(ticks))
    @test isempty(ticks)
    @test a.simulations_completed == t.simulations_completed == 3
    @test sum(branch.visits for branch in a.root.branches) == 3
    @test a.action == t.action
    @test [branch.q for branch in a.root.branches] == [branch.q for branch in t.root.branches]
    @test_throws ArgumentError search(fixed, b; limit=0)
    @test_throws ArgumentError search(fixed, b; limit=3)
    @test_throws ArgumentError SysAdminRBAPolicy(model; particles=0)

    for topology in (:independent, :linear)
        model = SysAdminPOMDP(3, topology)
        log = IOBuffer()
        settings = (; steps=20, simulation_seed=42, planner_seed=1,
                    planning=(; horizon=10, simulations=8, particles=24))
        result = run_trial(model; settings..., log, profile_components=true)
        replay = run_trial(model; settings...)
        @test result.simulations_completed == 160
        @test result.total_reward == replay.total_reward
        @test result.discounted_reward == replay.discounted_reward
        @test any(timer -> timer.component == :resampling && timer.calls == 20, result.timing.components)
        start, events... = split(String(take!(log)), '\n'; keepempty=false)
        @test occursin("\"planner\":\"R-BA-POMCP\"", start)
        @test occursin("\"prior_row_counts\":10000.0", start)
        @test occursin("\"particles\":24", start)
        decisions = events[1:end-1]
        @test length(decisions) == result.steps == 20
        @test [parse(Int, match(r"\"lookahead\":(\d+)", event)[1]) for event in decisions] ==
            [min(10, remaining) for remaining in 20:-1:1]
        rewards = [parse(Float64, match(r"\"reward\":(-?\d+\.\d+)", event)[1]) for event in decisions]
        @test result.total_reward == sum(rewards)
        @test result.discounted_reward ≈ sum(discount(model)^(i - 1) * r for (i, r) in enumerate(rewards))
    end
end

@testset "Batch artifacts" begin
    mktempdir() do directory
        path = joinpath(directory, "fixture.toml")
        open(path, "w") do io
            TOML.print(io, Dict("model" => Dict("machines" => 1, "topology" => "independent"),
                "experiment" => Dict("trials" => 2, "steps" => 2, "output_directory" => "output"),
                "planning" => Dict("simulations" => 4), "filtering" => Dict("particles" => 6)))
        end
        output = run_r_ba_pomcp_experiment(path; io=devnull)
        @test length(readlines(output.episodes_path)) == 3
        @test length(readlines(output.summary_path)) == 2
        @test read(joinpath(output.directory, "config.toml")) == read(path)
        @test isfile(joinpath(output.directory, "trial_0002", "timing.json"))
        start, step, _, _ = readlines(joinpath(output.directory, "trial_0002", "episode.jsonl"))
        @test occursin("\"simulation_seed\":43", start)
        @test occursin("\"planner_seed\":2", start)
        @test occursin("\"posterior_size\":6", step)
    end
end
