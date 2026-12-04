using Test
using POMDPs
using POMDPTools
using Distributions: Beta, quantile

if !isdefined(@__MODULE__, :run_adaptive_example)
    include(joinpath(@__DIR__, "..", "examples", "run_adaptive.jl"))
end

@testset "BAR-POMDP CDF planning and configuration" begin
    DS = DroneSurveillanceAdaptive
    all_faults = ntuple(_ -> true, 6)
    p = DS.DroneSurveillancePOMDP(region_B=DS.DSPos(3,3), obstacles=DS.DSPos[])
    s = DS.adaptive_state(p, DS.DSState((3,2)), all_faults)
    b = DS.ExactAdaptiveBelief(p, s)
    vf = DS.RobustValueFunction(p; horizon=2, epsilon=0.1)
    @test vf.uncertainty == :cdf

    # With two successors the goal mass is minimized at its lower Beta bound.
    low = quantile(Beta(2,2), 0.1/4)
    goal = DS.backup_action(p,b,1,1,vf)
    @test goal.value ≈ low
    selected = only(values(goal.selected_rows._rows))
    @test collect(selected.theta) ≈ [1-low, low]
    @test selected.bounds !== nothing && selected.tau === nothing
    @test all(DS.is_goal, support(DS.exact_belief_update(p,b,1,DS.TERMINAL_OBSERVATION,goal.selected_rows)))

    set = DS.build_row_cdf(p,s,1; epsilon=0.1)
    changed = DS.adaptive_state(p, s.config, s.mode,
        DS.increment_count(p,s.counts,DS.CountKey(p,s.config,s.mode,1,set.successors[1]...)))
    @test_throws ArgumentError DS.robust_transition(p,changed,1,collect(selected.theta); uncertainty_set=set)

    # A rotation has two possible headings. After the observation the policy
    # can favor either heading's goal-reaching action. Search the whole line.
    result = DS.backup_action(p,b,5,0,vf)
    east = DS.adaptive_state(p,DS.DSState(s.config.quad,90),all_faults)
    observations = collect(POMDPs.observations(p))
    north_likelihood = [pdf(observation(p,5,s),o) for o in observations]
    east_likelihood = [pdf(observation(p,5,east),o) for o in observations]
    reference(q) = discount(p) * low * sum(max.((1-q).*north_likelihood,q.*east_likelihood))
    grid_minimum = minimum(reference(q) for q in range(low,1-low; length=2001))
    @test result.value ≈ grid_minimum atol=3e-6
    @test result.gap <= vf.options.gap_tolerance/2
    @test collect(only(values(result.selected_rows._rows)).theta) ≈ [0.5,0.5] atol=2e-5

    @testset "Most Probable beliefs feed the backward sweep" begin
        exact = DS.RobustValueFunction(p;horizon=3,epsilon=0.1)
        large = DS.RobustValueFunction(p;horizon=3,epsilon=0.1,planning_particles=100)
        exact_fit = DS.fit_value_function!(exact,b)
        large_fit = DS.fit_value_function!(large,b)
        @test exact_fit.points == large_fit.points
        @test [r.value for r in exact_fit.root_decision.action_results] ≈
              [r.value for r in large_fit.root_decision.action_results]

        limited = DS.RobustValueFunction(p;horizon=3,epsilon=0.1,planning_particles=1)
        fit = DS.fit_value_function!(limited,b)
        @test fit.points < exact_fit.points
        @test all(length(states) <= 1 for ((n,states),_) in limited._families if n > 0)
        prepared = DS.prepare_robust_action!(limited,DS.planning_support(limited,b),5)
        full_children = DS.bayesian_training_beliefs(p,b,prepared)
        retained = limited._child_supports[(b,5)]
        @test all(length(states) == 1 for states in retained)
        for (full,states) in zip(full_children,retained)
            @test full._logprobs[only(states)] == maximum(values(full._logprobs))
        end
        for (z,scores) in enumerate(DS.alpha_scores(limited,prepared,0,retained))
            @test all(iszero, scores[[!(child in retained[z]) for child in prepared.children],:])
        end
        decision = fit.root_decision
        @test length(decision.action_results) == length(actions(p))
        @test 0 < decision.value <= 1
        for r in decision.action_results, row in values(r.selected_rows._rows)
            @test length(row.theta) == 2 && sum(row.theta) ≈ 1
        end
        policy = DS.RecedingHorizonRobustPolicy(limited;H=3,particles=128)
        a = action(policy,b)
        selected = policy._policy._pending.selected_rows
        expected = DS.exact_belief_update(p,b,a,DS.TERMINAL_OBSERVATION,selected)
        @test update(updater(policy),b,a,DS.TERMINAL_OBSERVATION)._logprobs == expected._logprobs
        @test policy._filter_report.budget == 128
    end

    mktempdir() do directory
        function config(name, method, filter="")
            path = joinpath(directory, name * ".toml")
            write(path, """
                [simulation]
                episode_horizon = 2
                [planning]
                lookahead = 2
                $method
                [filtering]
                $filter
                [output]
                directory = "runs"
                generate_gif = false
                """)
            return ["--config", path]
        end
        default = config("default", "")
        explicit = config("explicit", "uncertainty = \"cdf\"")
        particle = config("particle", "uncertainty = \"cdf\"", "particles = 128")
        @test adaptive_example_settings(default).output_root == joinpath(directory,"runs")
        @test adaptive_example_settings(default).uncertainty == adaptive_example_settings(explicit).uncertainty == :cdf
        @test_throws ArgumentError adaptive_example_settings([default...,"--lookahead","1"])
        @test_throws ArgumentError adaptive_example_settings(config("typo", "epslion = 0.1"))
        @test_throws ArgumentError adaptive_example_settings(config("invalid", "uncertainty = \"other\""))
        @test_throws ArgumentError adaptive_example_settings(config("zero_budget", "particles = 0"))
        approximate = adaptive_example_settings(config("planning_particles", "particles = 16", "particles = 128"))
        @test approximate.planning_particles == 16 && approximate.particles == 128
        @test adaptive_example_problem(approximate).policy.value_function.planning_particles == 16
        exact_run, explicit_run, particle_run = [run_adaptive_example(args; io=nothing) for args in (default,explicit,particle)]
        @test all(r -> r.steps == 2, (exact_run, explicit_run, particle_run))
        @test all(r -> r.policy._policy.value_function.uncertainty == :cdf, (exact_run, explicit_run, particle_run))
        @test [step.decision for step in exact_run.history] == [step.decision for step in explicit_run.history]
        @test particle_run.particle_count == 128
        log = read(exact_run.log_path,String)
        @test occursin("\"uncertainty\":\"cdf\"",log) && occursin("\"lower\":[",log) && occursin("\"upper\":[",log)
        @test occursin("\"run_settings\":",log) && occursin("default.toml",log)
        lines = split(log,'\n')
        started = findfirst(l -> occursin("\"event\":\"belief_generation\",\"step\":1,\"status\":\"started\"",l),lines)
        completed = findfirst(l -> occursin("\"event\":\"belief_generation\",\"step\":1,\"status\":\"completed\"",l),lines)
        first_decision = findfirst(l -> occursin("\"event\":\"decision\",\"step\":1,",l),lines)
        @test started !== nothing && completed !== nothing && first_decision !== nothing &&
            started < completed < first_decision
        console_log = read(exact_run.console_log_path,String)
        @test occursin("Planning step 1 | belief layer B1 of B1 completed",console_log)
    end
end
