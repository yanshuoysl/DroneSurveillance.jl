using Test
using Random
import POMDPs
using Distributions: Dirichlet

if !isdefined(@__MODULE__, :RBAPOMCP)
    include(joinpath(@__DIR__, "..", "src", "RBAPOMCP.jl"))
end

@testset "R-BA-POMCP" begin
    BA = RBAPOMCP
    DS = DroneSurveillanceAdaptive
    model = DS.DroneSurveillancePOMDP(size=(3, 3), region_B=(1, 3),
        obstacles=DS.DSPos[], camera=DS.KnownCamera(correct_probability=1.0))
    start = DS.initial_adaptive_state(model)
    forward = DS.ACTIONS_DICT[:forward]
    moved = DS.commanded_config(start.config, forward)
    failed = DS.successor_modes(start.mode)[2]
    favored = DS.CountKey(model, start.config, start.mode, forward, moved, failed)
    counts = DS.DirichletCounts(Dict(favored => 10_000))
    s = DS.adaptive_state(model, start.config, start.mode, counts)

    @testset "Algorithm 4 uses one Dirichlet draw per row and trajectory" begin
        dynamics = BA.DroneDynamics(model)
        rng = MersenneTwister(73)
        key = (s.config, s.mode, forward)
        destinations = DS.feasible_successors(model, key...)
        alpha = DS.count_row(counts, key..., destinations)
        expected = rand(copy(rng), Dirichlet(Float64.(alpha)))
        root_model = BA.RootModel(counts)
        sp, o = BA.sampled_step(rng, dynamics, root_model, s, forward)
        first_row = root_model.rows[key]
        @test first_row.p == expected
        @test sp.counts === s.counts
        @test o == rand(rng, POMDPs.observation(model, forward, sp))
        for _ in 1:5
            BA.sampled_step(rng, dynamics, root_model, s, forward)
        end
        @test root_model.rows[key] === first_row
        @test length(root_model.rows) == 1

        next_simulation = BA.RootModel(counts)
        BA.sampled_step(rng, dynamics, next_simulation, s, forward)
        @test next_simulation.rows[key].p != first_row.p
        @test counts.increments == Dict(favored => 10_000)
    end

    @testset "UCT traverses observation histories without changing particles" begin
        p = BA.RBAPolicy(model; simulations=384, horizon=3)
        b = BA.initial_belief(p)
        a, root = BA.search(p, b)
        @test root.visits == sum(root.action_visits) == p.simulations
        @test all(>(0), root.action_visits)
        @test root.values[a] == maximum(root.values)
        @test any(child -> child.visits > 0, values(root.children))
        @test all(key -> last(key) != DS.TERMINAL_OBSERVATION, keys(root.children))
        @test all(s -> isempty(s.counts.increments), b.particles)
        @test BA.search(p, b; limit=0).root.visits == 0
    end

    @testset "Simulation budget modes" begin
        default = BA.RBAPolicy(model; simulations=12, horizon=2, particles=8)
        fixed = BA.RBAPolicy(model; simulations=12, horizon=2, particles=8,
            simulation_budget_mode=:simulations, simulation_time_budget_seconds=1.0)
        b = BA.initial_belief(default)
        expected = BA.search(default, b)
        ticks = UInt[0, 2_000_000_000]
        counted = BA.search(fixed, b; clock=() -> popfirst!(ticks))
        @test isempty(ticks)
        @test counted.simulations_completed == counted.root.visits == 12
        @test counted.simulation_elapsed_seconds == 2.0
        @test counted.action == expected.action
        @test counted.root.action_visits == expected.root.action_visits
        @test counted.root.values == expected.root.values

        timed = BA.RBAPolicy(model; simulations=1, horizon=2, particles=8,
            simulation_budget_mode=:time_budget, simulation_time_budget_seconds=1.0)
        ticks = UInt[0, 400_000_000, 800_000_000, 1_200_000_000]
        budgeted = BA.search(timed, b; clock=() -> popfirst!(ticks))
        @test isempty(ticks)
        @test budgeted.simulations_completed == budgeted.root.visits == 3
        @test budgeted.simulation_elapsed_seconds == 1.2

        ticks = UInt[0, 1_000_000_000]
        at_deadline = BA.search(timed, b; clock=() -> popfirst!(ticks))
        @test isempty(ticks)
        @test at_deadline.simulations_completed == 1
        @test at_deadline.simulation_elapsed_seconds == 1.0
        no_lookahead = BA.search(timed, b; limit=0)
        @test no_lookahead.simulations_completed == 0
        @test no_lookahead.simulation_elapsed_seconds == 0.0
        @test_throws ArgumentError BA.RBAPolicy(model; simulations=0)
        @test_throws ArgumentError BA.RBAPolicy(model; simulation_budget_mode=:unknown)
        @test_throws ArgumentError BA.RBAPolicy(model; simulation_budget_mode=:time_budget,
            simulation_time_budget_seconds=0.0)
    end

    @testset "Real observation rejection increments one transition count" begin
        p = BA.RBAPolicy(model; particles=128)
        up = POMDPs.updater(p)
        b = BA.BAParticleBelief(fill(s, p.particles))
        obs = rand(MersenneTwister(1), POMDPs.observation(model, forward, moved))
        posterior = POMDPs.update(up, b, forward, obs)
        @test length(posterior) == p.particles
        @test all(sp -> sp.config == moved, posterior.particles)
        @test count(sp -> sp.mode == failed, posterior.particles) > 120
        for sp in posterior.particles
            key = DS.CountKey(model, s.config, s.mode, forward, sp.config, sp.mode)
            @test sp.counts == DS.increment_count(s.counts, key)
        end
        @test s.counts.increments == Dict(favored => 10_000)
        @test POMDPs.update(up, b, forward, DS.TERMINAL_OBSERVATION) === b
        @test_throws ArgumentError POMDPs.update(up, b, forward, DS.DSObservation(4, 4, 4))
    end

    @testset "Shared simulator faults and signed rewards" begin
        model = DS.DroneSurveillancePOMDP(size=(3, 3), region_B=(1, 2), obstacles=DS.DSPos[])
        p = BA.RBAPolicy(model; simulations=128, horizon=3, particles=32)
        win = BA.simulate_r_ba_pomcp(p; H=1, N_f=0)
        @test win.reason == :goal
        @test win.total_reward == 1.0
        @test first(win.history).a == forward
        @test win.final_belief === first(win.history).b

        faulty = BA.simulate_r_ba_pomcp(p; H=1, N_f=1, fault_steps=[1], fault_actions=[forward])
        step = first(faulty.history)
        @test faulty.reason == :horizon
        @test faulty.total_reward == 0.0
        @test step.a == forward
        @test step.fault_event == (; step=1, action=forward)
        @test step.sp.mode[forward]
        @test step.s.config == step.sp.config
        @test faulty.final_belief !== step.b

        edge = DS.adaptive_state(model, DS.DSState((3, 3)))
        crash = BA.simulate_r_ba_pomcp(p; H=1, N_f=0, initial_state=edge)
        @test first(crash.history).a == forward
        @test crash.reason == :collision
        @test crash.total_reward == -1.0
    end

    @testset "Episode records root values and visits" begin
        p = BA.RBAPolicy(model; simulations=32, horizon=3, particles=8)
        expected = BA.search(p, BA.initial_belief(p); limit=1)
        console, events = IOBuffer(), IOBuffer()
        logger = DS.EpisodeLogger(console, events; details=true)
        episode = BA.simulate_r_ba_pomcp(p; H=1, N_f=0, logger)
        step = only(episode.history)
        @test episode.simulations_completed == expected.simulations_completed
        @test BA.simulate_r_ba_pomcp(p; H=0, N_f=0).simulations_completed == 0
        action_values = [(; action, value) for (action, value) in enumerate(expected.root.values)]
        @test step.a == expected.action
        @test step.decision.lookahead == 1
        @test step.decision.value == expected.root.values[expected.action]
        @test step.decision.action_values == action_values

        candidates = [(; estimate..., visits=expected.root.action_visits[estimate.action])
                      for estimate in action_values]
        encoded = IOBuffer()
        DS.episode_json(encoded, candidates)
        decision_log = only(line for line in split(String(take!(events)), '\n')
                            if occursin("\"event\":\"decision\"", line))
        @test occursin("\"candidates\":" * String(take!(encoded)), decision_log)
        @test occursin("\"simulations_completed\":32", decision_log)
        @test occursin("\"simulation_elapsed_seconds\":", decision_log)
        console_log = String(take!(console))
        @test occursin("action values:", console_log)
        @test occursin("action visits:", console_log)
    end
end
