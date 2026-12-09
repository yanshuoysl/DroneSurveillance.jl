using Test
using POMDPs
using Random
if !isdefined(@__MODULE__, :BARPOMCP)
    include(joinpath(@__DIR__, "..", "src", "BARPOMCP.jl"))
end

@testset "BAR-POMCP simulation budget modes" begin
    DS = DroneSurveillanceAdaptive
    model = DS.DroneSurveillancePOMDP(size=(3,3), region_B=(1,3), obstacles=DS.DSPos[])
    belief = DS.ExactAdaptiveBelief(model)
    fixed = BARPOMCP.BARPolicy(model; simulations=3, horizon=2,
        simulation_budget_mode=:simulations, simulation_time_budget_seconds=0.0)
    counted = BARPOMCP.search(fixed, belief; clock=() -> error("fixed-count search read the clock"))
    @test counted.simulations_completed == counted.root.visits == 3

    timed = BARPOMCP.BARPolicy(model; simulations=1, horizon=2,
        simulation_budget_mode=:time_budget, simulation_time_budget_seconds=1.0)
    ticks = UInt[0, 400_000_000, 800_000_000, 1_000_000_000]
    budgeted = BARPOMCP.search(timed, belief; clock=() -> popfirst!(ticks))
    @test isempty(ticks)
    @test budgeted.simulations_completed == budgeted.root.visits == 3
    @test budgeted.action == counted.action
    @test [(x.q, x.visits) for x in budgeted.root.branches] == [(x.q, x.visits) for x in counted.root.branches]

    ticks = UInt[0, 1_200_000_000]
    @test BARPOMCP.search(timed, belief; clock=() -> popfirst!(ticks)).simulations_completed == 1
    @test isempty(ticks)
    @test BARPOMCP.simulate_bar_pomcp(timed; H=0, N_f=0).simulations_completed == 0
    @test_throws ArgumentError BARPOMCP.BARPolicy(model; simulations=0)
    @test_throws ArgumentError BARPOMCP.BARPolicy(model; simulation_budget_mode=:unknown)
    @test_throws ArgumentError BARPOMCP.BARPolicy(model; simulation_budget_mode=:time_budget,
        simulation_time_budget_seconds=0.0)
end

@testset "BAR-POMCP one-step signed reward backup" begin
    DS = DroneSurveillanceAdaptive
    p = DS.DroneSurveillancePOMDP(size=(3,3), region_B=(1,2), obstacles=DS.DSPos[])
    s = DS.initial_adaptive_state(p)
    other = DS.adaptive_state(p, DS.DSState((2,2)))
    b = DS.ExactAdaptiveBelief(p, [s=>0.8, other=>0.2])
    for method in (:pdf,:cdf)
        policy = BARPOMCP.BARPolicy(p; simulations=36, horizon=1, uncertainty=method,
                                    particles=nothing)
        result = BARPOMCP.search(policy,b)
        root = result.root
        @test root.branches[result.action].q == root.value == maximum(x.q for x in root.branches)
        @test root.visits == sum(x.visits for x in root.branches) == 36
        @test all(x -> x.visits > 0, root.branches)
        for (a,branch) in enumerate(root.branches)
            expected = 0.0
            for (state,weight) in b
                set = if method == :pdf
                    DS.build_row_hdr(p,state,a; epsilon=policy.epsilon,
                        n_samples=policy.hdr_samples,rng=MersenneTwister(policy.seed))
                else
                    DS.build_row_cdf(p,state,a; epsilon=policy.epsilon)
                end
                costs = [r == DS.UNSAFE_CONFIG ? -1.0 : Float64(r.quad == p.region_B)
                         for (r,_) in set.successors]
                row = branch.rows[DS.freeze_hyperstate(state)]
                @test collect(row.theta) in set
                minimum_row = method == :pdf ? DS.minimize_hdr_row(set,costs) : DS.minimize_cdf_row(set,costs)
                expected += weight * minimum_row.value
            end
            @test branch.q ≈ expected atol=1e-9
        end
        for child in values(root.children), key in keys(child.mass)
            @test isempty(key.increments)
        end
        @test isempty(s.counts.increments)
    end
end

@testset "BAR-POMCP observation-weighted continuation" begin
    DS = DroneSurveillanceAdaptive
    p = DS.DroneSurveillancePOMDP(size=(3,3), region_B=(1,3), obstacles=DS.DSPos[])
    s = DS.initial_adaptive_state(p)
    policy = BARPOMCP.BARPolicy(p; simulations=1, horizon=2)
    result = BARPOMCP.search(policy, DS.ExactAdaptiveBelief(p))
    root = result.root
    empty!(root.children)
    cache = BARPOMCP.SearchCache(root)
    BARPOMCP.backup!(policy, cache, root)
    a = DS.ACTIONS_DICT[:forward]
    o = DS.DSObservation(3,2,1)
    child = BARPOMCP.HistoryNode(Dict(DS.freeze_hyperstate(s)=>1.0), root.branches[a].set)
    child.value = 0.75
    root.children[(a,o)] = child
    BARPOMCP.backup!(policy, cache, root, (a,))
    incremental = [branch.q for branch in root.branches]
    BARPOMCP.backup!(policy, BARPOMCP.SearchCache(), root)
    @test incremental == [branch.q for branch in root.branches]
    set = DS.build_row_cdf(p,s,a;epsilon=policy.epsilon)
    costs = [0.75 * pdf(observation(p,a,r),o) for (r,_) in set.successors]
    @test minimum(costs) < maximum(costs)
    @test root.branches[a].q ≈ DS.minimize_cdf_row(set,costs).value
    @test root.branches[DS.ACTIONS_DICT[:backward]].q < 0
    @test root.branches[DS.ACTIONS_DICT[:rotate_clockwise]].q == 0

    key = DS.freeze_hyperstate(s)
    row = root.branches[a].rows[key]
    child.value = 0.5
    BARPOMCP.backup!(policy, cache, root, (a,))
    @test root.branches[a].q ≈ incremental[a] * 2/3
    @test root.branches[a].rows[key] === row

    child.value = -0.5
    BARPOMCP.backup!(policy, cache, root, (a,))
    @test root.branches[a].q ≈ DS.minimize_cdf_row(set, (-2/3) .* costs).value
    @test root.branches[a].rows[key].theta != row.theta
end

@testset "Shared terminal observation and selected rollout model" begin
    DS = DroneSurveillanceAdaptive
    p = DS.DroneSurveillancePOMDP(size=(3,3), region_B=(1,2), obstacles=DS.DSPos[])
    start = DS.initial_adaptive_state(p)
    edge = DS.adaptive_state(p, DS.DSState((3,3),start.config.heading))
    b = DS.ExactAdaptiveBelief(p, [start=>0.5, edge=>0.5])
    policy = BARPOMCP.BARPolicy(p; simulations=1, horizon=1, seed=12)
    set = BARPOMCP.BARUncertaintySet(policy)
    root = BARPOMCP.search(policy, b, set).root
    a = DS.ACTIONS_DICT[:forward]
    child = only(values(root.children))
    @test root.children[(a, DS.TERMINAL_OBSERVATION)] === child
    @test only(keys(child.mass)).outcome == DS.UNSAFE_STATE
    @test child.value == 0.0
    saved_value = root.branches[a].q

    # Goal and collision share an observation, but terminal entry rewards
    # depend on the latent destination and get zero continuation.
    child.value = 0.75
    BARPOMCP.backup!(policy, BARPOMCP.SearchCache(), root)
    expected = 0.0
    for (s, weight) in b
        region = DS.build_row_cdf(p,s,a; epsilon=policy.epsilon)
        costs = [r == DS.UNSAFE_CONFIG ? -1.0 : Float64(r.quad == p.region_B)
                 for (r,_) in region.successors]
        expected += weight * DS.minimize_cdf_row(region,costs).value
    end
    @test saved_value < 0.0
    @test root.branches[a].q ≈ expected
    @test root.branches[a].q == saved_value

    key = DS.freeze_hyperstate(start)
    branch = root.branches[a]
    sibling = root.branches[DS.ACTIONS_DICT[:backward]]
    @test branch.set === sibling.set === set
    @test BARPOMCP.selected_row(branch, key, a) === branch.rows[key]
    # During a rollout from the sibling, action a uses its model's feasible
    # completion, even though branch a itself has optimized this row.
    completion = BARPOMCP.selected_row(sibling, key, a)
    region = DS.build_row_cdf(p,start,a; epsilon=policy.epsilon)
    @test collect(completion.theta) == DS.training_row(region)
    @test completion.theta != branch.rows[key].theta
end

@testset "BAR-POMCP uses the BAR-POMDP CDF region for each count hypothesis" begin
    DS = DroneSurveillanceAdaptive
    p = DS.DroneSurveillancePOMDP(size=(2,2), region_B=(1,2), obstacles=DS.DSPos[])
    s = DS.initial_adaptive_state(p)
    a = DS.ACTIONS_DICT[:forward]
    counts = DS.parameter_update_transition(p,s,a,s.config,s.mode).val
    stayed = DS.adaptive_state(p,s.config,s.mode,counts)
    b = DS.ExactAdaptiveBelief(p, [s=>0.5, stayed=>0.5])
    policy = BARPOMCP.BARPolicy(p; simulations=1,horizon=1,epsilon=0.1)
    set = BARPOMCP.BARUncertaintySet(policy)
    root = BARPOMCP.search(policy,b,set).root
    branch = root.branches[a]
    for (state, _) in b
        region = DS.build_row_cdf(p,state,a;epsilon=0.1).region
        selected = branch.rows[DS.freeze_hyperstate(state)]
        @test selected.epsilon == 0.1
        @test selected.alpha == Tuple(region.phi)
        @test selected.bounds == (Tuple(region.lower),Tuple(region.upper))
    end
    @test branch.rows[DS.freeze_hyperstate(s)].bounds != branch.rows[DS.freeze_hyperstate(stayed)].bounds
    sp, _ = BARPOMCP.step(policy, stayed, a, branch)
    @test sp.counts == stayed.counts

    key = DS.freeze_hyperstate(s)
    forward = BARPOMCP.rowdata(set, key, a).set
    rotation = BARPOMCP.rowdata(set, key, DS.ACTIONS_DICT[:rotate_clockwise]).set
    @test forward.successors != rotation.successors
    @test forward.region === rotation.region
    wider = DS.build_row_cdf(p,s,a; epsilon=0.05, region_cache=set.cdf_regions)
    @test wider.region.lower != forward.region.lower
end

@testset "BAR-POMCP physical fault and real filtering" begin
    DS = DroneSurveillanceAdaptive
    p = DS.DroneSurveillancePOMDP(size=(2,2), region_B=(1,2), obstacles=DS.DSPos[])
    policy = BARPOMCP.BARPolicy(p; simulations=18, horizon=3, particles=nothing)
    episode = BARPOMCP.simulate_bar_pomcp(policy; H=2, N_f=1, fault_steps=[1], fault_actions=[1])
    first_step = first(episode.history)
    @test first_step.a == 1
    @test first_step.sp.config == first_step.s.config
    @test first_step.fault_event == (;step=1, action=1)
    @test length(first_step.bp) > 1
    @test all(sum(values(state.counts.increments)) == 1 for (state, _) in first_step.bp)
    @test first_step.sp.mode[1]
    @test first_step.r == 0.0

    b = DS.ExactAdaptiveBelief(p)
    result = BARPOMCP.search(BARPOMCP.BARPolicy(p; simulations=18,horizon=3,particles=nothing), b)
    o = first_step.o
    expected = DS.exact_belief_update(p,b,result.action,o,
                DS.BeliefTransitionRows(p,b,result.action,result.rows))
    fresh = BARPOMCP.BARPolicy(p; simulations=18,horizon=3,particles=nothing)
    a = action(fresh,b)
    @test a == result.action
    @test update(updater(fresh),b,a,o)._logprobs == expected._logprobs
end

@testset "BAR-POMCP signed physical rewards and terminal continuation" begin
    DS = DroneSurveillanceAdaptive
    p = DS.DroneSurveillancePOMDP(size=(3,3), region_B=(1,2), obstacles=[DS.DSPos(2,2)])
    b = DS.ExactAdaptiveBelief(p)
    for (position, reason, reward) in (((1,1), :goal, 1.0),
                                        ((2,1), :collision, -1.0),
                                        ((3,3), :collision, -1.0))
        policy = BARPOMCP.BARPolicy(p; simulations=12, horizon=1, particles=nothing)
        state = DS.adaptive_state(p, DS.DSState(position))
        reward_io = IOBuffer()
        # Use the same prior to select forward, then exercise all three physical
        # outcomes with controlled starting states.
        episode = BARPOMCP.simulate_bar_pomcp(policy; H=1, N_f=0,
            initial_state=state, initial_belief=b, reward_io)
        @test episode.reason == reason
        @test only(episode.history).r == episode.total_reward == reward
        @test String(take!(reward_io)) == "step,reward\n1,$reward\n"
        root = BARPOMCP.search(policy, b).root
        branch = root.branches[DS.ACTIONS_DICT[:forward]]
        @test BARPOMCP.rollout(policy, episode.final_state, 0, 1, branch) == 0.0
        @test BARPOMCP.simulate!(policy, BARPOMCP.SearchCache(), root, episode.final_state, 0, 1) == 0.0

        # Roll out under initially feasible rows to sample both ordinary
        # moves and terminal entries within the one-step horizon.
        leaf = BARPOMCP.HistoryNode(Dict(DS.freeze_hyperstate(state)=>1.0),
            BARPOMCP.BARUncertaintySet(policy))
        returns = Set(BARPOMCP.rollout(policy, state, 0, 1, first(leaf.branches)) for _ in 1:96)
        expected = reason == :goal ? Set([-1.0, 0.0, 1.0]) : Set([-1.0, 0.0])
        @test returns == expected
    end
end
