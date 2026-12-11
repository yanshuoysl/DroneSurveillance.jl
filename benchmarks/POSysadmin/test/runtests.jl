using POSysadmin
using POMDPs
using POMDPTools: HistoryRecorder, RandomPolicy, discounted_reward
using Random: AbstractRNG, MersenneTwister
import Random: rand
using Test

# Replay uniform draws so the order of failures, reboot, and observation is testable.
mutable struct ReplayRNG <: AbstractRNG
    draws::Vector{Float64}
    next::Int
end

function rand(rng::ReplayRNG)
    draw = rng.draws[rng.next]
    rng.next += 1
    return draw
end

@testset "Fork-compatible POSysadmin simulator" begin
    independent = SysAdminPOMDP(3, :independent)
    linear = SysAdminPOMDP(3, :linear)
    rng = MersenneTwister(17)

    @test states(linear) == 0:7
    @test actions(linear) == 0:5
    @test observations(linear) == 0:1
    @test rand(rng, initialstate(linear)) == 7
    @test all(s -> !isterminal(linear, s), states(linear))
    @test discount(linear) == 0.95

    # The C++ step performs both subtractions in float before computing pow.
    base_survival = Float64(1f0 - 0.025f0)
    neighbor_survival = Float64(1f0 - 0.075f0)
    reboot_prob = Float64(0.95f0)

    @test pdf(transition(independent, 2, 1), 2) == base_survival
    @test pdf(transition(linear, 2, 1), 2) == base_survival * neighbor_survival^2
    @test pdf(transition(linear, 1, 0), 1) == base_survival * neighbor_survival
    @test pdf(transition(linear, 0, 4), 2) == reboot_prob
    @test pdf(transition(linear, 0, 4), 0) == 1 - reboot_prob
    @test pdf(transition(linear, 0, 1), 0) == 1.0
    @test pdf(transition(independent, 2, 4), 0) ≈ (1 - base_survival) * (1 - reboot_prob)

    for model in (SysAdminPOMDP(1, :linear), independent, linear)
        @test stateindex.(Ref(model), states(model)) == 1:length(states(model))
        @test actionindex.(Ref(model), actions(model)) == 1:length(actions(model))
        @test obsindex.(Ref(model), observations(model)) == 1:length(observations(model))
        for s in states(model), a in actions(model)
            row = transition(model, s, a)
            @test sum(pdf(row, sp) for sp in states(model)) ≈ 1.0
            @test reward(model, s, a) ≈ sum(pdf(row, sp) * reward(model, s, a, sp)
                                            for sp in states(model))
            for sp in states(model)
                target_mask = 1 << (a % model.n)
                if !iszero(sp & ~(s | (a >= model.n ? target_mask : 0)))
                    @test pdf(row, sp) == 0.0
                end
                o = Int(!iszero(sp & target_mask))
                @test pdf(observation(model, a, sp), o) == Float64(0.95f0)
                @test pdf(observation(model, a, sp), 1 - o) == 1 - Float64(0.95f0)
                @test reward(model, s, a, sp) == count_ones(sp) - (a >= model.n)
            end
        end
    end

    # Newly failed machines influence the next step's neighbors only.
    replay = ReplayRNG([0.99, 0.95, 0.0, 0.0], 1)
    @test gen(linear, 7, 1, replay) == (sp=6, o=1, r=2.0)
    @test replay.next == 5

    # Reboot runs after failures and reports the resulting state with sensor noise.
    replay = ReplayRNG([0.99, 0.0, 0.0, 0.1, 0.99], 1)
    @test gen(linear, 1, 3, replay) == (sp=1, o=0, r=0.0)
    @test replay.next == 6
    replay = ReplayRNG([0.99, 0.0, 0.0, 0.99, 0.0], 1)
    @test gen(linear, 1, 3, replay) == (sp=0, o=0, r=-1.0)
    @test replay.next == 6

    # Even an already failed machine consumes a failure draw.
    replay = ReplayRNG([0.0, 0.99, 0.0, 0.0], 1)
    @test gen(linear, 2, 1, replay) == (sp=0, o=0, r=0.0)
    @test replay.next == 5

    simulator = HistoryRecorder(; rng, max_steps=DEFAULT_HORIZON)
    history = simulate(simulator, linear, RandomPolicy(linear; rng))
    @test length(history) == DEFAULT_HORIZON == 10
    @test first(history).s == 7
    @test discounted_reward(history) ≈ sum(discount(linear)^(t - 1) * step.r
                                           for (t, step) in enumerate(history))
end
