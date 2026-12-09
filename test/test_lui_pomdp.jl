using Test
using Random
using POMDPs

if !isdefined(@__MODULE__, :LUIPOMDP)
    include(joinpath(@__DIR__, "..", "src", "LUIPOMDP.jl"))
end
using .LUIPOMDP
import .DroneSurveillanceAdaptive as LUIDrone
const LUI = LUIPOMDP

@testset "LUI release and paper arithmetic" begin
    options = LUIOptions(strength_cap=(20, 30))
    prior = LUI.IntervalRow([0.2, 0.2], [0.7, 0.8], (5, 10))
    agreement = LUI.update_interval(prior, [1, 1], options)
    @test agreement.lower ≈ [0.25, 0.25]
    @test agreement.upper ≈ [8/12, 9/12]
    @test agreement.strength == (7, 12)

    conflict = LUI.update_interval(prior, [2, 0], options)
    @test conflict.lower ≈ [3/7, 1/7]
    @test conflict.upper ≈ [5.5/7, 4/7]
    @test LUI.update_interval(prior, [20, 0], options).strength == (20, 30)
    reference = LUIOptions(strength_cap=(20, 30), semantics=:reference)
    @test LUI.update_interval(prior, [1, 1], reference).lower ≈ fill(2/7, 2)
    @test LUI.update_interval(prior, [2, 0], reference).lower ≈ [4/12, 2/12]
    @test LUI.update_interval(prior, [20, 0], reference).strength == (20, 20)
    @test LUI.update_interval(LUI.prior_row(1, options), [3], options).lower == [1.0]
    @test LUI.update_interval(prior, [0, 0], options) === prior
    @test sum(conflict.lower) <= 1 <= sum(conflict.upper)
    @test sum(LUI.nominal_row(conflict)) ≈ 1

    costs, destinations, scratch = [-1.0, 1.0], [1, 2], zeros(Int, 2)
    @test LUI.interval_expectation(prior, costs, destinations, [1, 2], scratch) ≈ -0.4
    @test LUI.interval_expectation(prior, costs, destinations, [2, 1], scratch) ≈ 0.6
end

@testset "Drone graph, posterior paths and doubling" begin
    DS = LUIDrone
    pomdp = DS.DroneSurveillancePOMDP(; size=(2, 2), obstacles=DS.DSPos[],
        camera=DS.KnownCamera(; correct_probability=0.25))
    model = LUIModel(pomdp; max_faults=1)
    learner = LUILearner(model, 6)
    prior = LUI.LUIBelief(model, learner.snapshot.nominal)
    o = DS.DSObservation(1, 1, 1)
    post = update(LUI.LUIUpdater(), prior, 1, o)
    support = findall(isfinite, post.logmass)
    @test length(support) == 7
    @test exp.(post.logmass[support]) ≈ fill(1/7, 7)
    for i in support
        state = model.states[i]
        @test state.config == (state.mode[1] ? first(model.states).config : DS.DSState((1, 2), 0))
    end
    sample = LUI.sample_hyperstate(post, MersenneTwister(1))
    key, n = only(sample.counts.increments)
    @test n == 1
    @test key.config == first(model.states).config && key.mode == DS.NOMINAL_MODE && key.action == 1
    @test key.next_config == sample.config && key.next_mode == sample.mode
    @test DS.count_value(sample.counts, key) == DS.DIRICHLET_PRIOR_COUNT + 1

    # A frozen left command can survive an otherwise unsafe boundary move.
    terminal = update(LUI.LUIUpdater(), prior, 3, DS.TERMINAL_OBSERVATION)
    @test all(i -> DS.is_unsafe(model.states[i]), findall(isfinite, terminal.logmass))
    survivor = update(LUI.LUIUpdater(), prior, 3, o)
    @test only(model.states[i].mode for i in findall(isfinite, survivor.logmass))[3]
    fixed = LUIModel(pomdp; max_faults=0)
    @test all(row -> row.lower == row.upper == [1.0], fixed.priors)

    estimator = learner.estimator
    LUI.collect_trajectory!(estimator, DS.DirichletCounts(Dict(key => 2)))
    @test LUI.epoch_ready(estimator)
    @test LUI.commit_epoch!(estimator) == 2
    LUI.collect_trajectory!(estimator, sample.counts)
    @test !LUI.epoch_ready(estimator)
    LUI.collect_trajectory!(estimator, sample.counts)
    @test LUI.epoch_ready(estimator)
    @test LUI.commit_epoch!(estimator) == 2
end

@testset "Training and held-out faulted simulation" begin
    DS = LUIDrone
    pomdp = DS.DroneSurveillancePOMDP(; size=(2, 2), obstacles=DS.DSPos[])
    model = LUIModel(pomdp; max_faults=1)
    learner = LUILearner(model, 6)
    initial_values = copy(learner.snapshot.robust)
    trajectory = (; fault_steps=[1], fault_actions=[1])
    epochs = []
    learn!(learner; trajectories=3, on_checkpoint=(metrics, _) -> push!(epochs, metrics),
        trajectory...)
    @test first(epochs).trajectories == 0
    @test last(epochs).trajectories == 3
    @test last(epochs).uncertain_samples > 0
    @test initial_values != learner.snapshot.robust
    @test isempty(learner.estimator.pending)

    rows = copy(learner.estimator.rows)
    result = simulate_lui(learner; trajectory...)
    @test 0 < result.steps <= learner.horizon
    @test [step.decision.stage for step in result.history] == [learner.horizon - t + 1 for t in 1:result.steps]
    @test first(result.history).fault_event == (; step=1, action=1)
    @test all(step -> step.r in (-1.0, 0.0, 1.0), result.history)
    @test result.total_reward == sum(step.r for step in result.history)
    sampled = LUI.sample_hyperstate(result.final_belief, MersenneTwister(33))
    @test sum(values(sampled.counts.increments)) == result.steps
    @test learner.estimator.rows == rows
end
