using Test
import JuMP
import HiGHS
import POMDPs

if !isdefined(@__MODULE__, :CARMCTS)
    include(joinpath(@__DIR__, "..", "src", "CARMCTS.jl"))
end
import .DroneSurveillanceAdaptive as DS
import .CARMCTS as CAR

# Independent reference for the small complete-support Bellman backup.
function car_reference_minimum(p, v, radius)
    lp = JuMP.Model(HiGHS.Optimizer)
    JuMP.set_silent(lp)
    k = length(p)
    JuMP.@variable(lp, q[1:k] >= 0)
    JuMP.@variable(lp, d[1:k] >= 0)
    JuMP.@constraint(lp, sum(q) == 1)
    JuMP.@constraint(lp, sum(d) <= 2radius)
    for i in eachindex(p)
        iszero(p[i]) && JuMP.fix(q[i], 0; force=true)
        JuMP.@constraint(lp, d[i] >= q[i] - p[i])
        JuMP.@constraint(lp, d[i] >= p[i] - q[i])
    end
    JuMP.@objective(lp, Min, sum(q .* v))
    JuMP.optimize!(lp)
    @assert JuMP.is_solved_and_feasible(lp)
    return JuMP.objective_value(lp)
end

function car_reference_transitions(model, s, a)
    successors = DS.feasible_successors(model, s.config, s.mode, a)
    return [(DS.adaptive_state(model, config, mode, s.counts), 1.0 / length(successors))
            for (config, mode) in successors]
end

function car_reference_reward(model, b, a)
    return sum(w * p * DS.adaptive_reward(model, s, a, sp)
        for (s, w) in b
        for (sp, p) in car_reference_transitions(model, s, a))
end

# Enumerate latent transitions and camera outcomes independently of the planner.
function car_two_step_reference(model, b, a, radius; particles=nothing)
    weights = Dict{DS.DSObservation,Vector{Pair{DS.AdaptiveState,Float64}}}()
    for (s, w) in b
        for (sp, p) in car_reference_transitions(model, s, a)
            for (o, z) in DS.weighted_iterator(POMDPs.observation(model, a, sp))
                z > 0 || continue
                push!(get!(() -> Pair{DS.AdaptiveState,Float64}[], weights, o), sp => w*p*z)
            end
        end
    end
    p = Float64[]
    v = Float64[]
    for entries in values(weights)
        push!(p, sum(last, entries))
        bp = DS.ExactAdaptiveBelief(model, entries)
        if particles !== nothing
            ranked = sort!(collect(bp); by=((s, w),) -> (-w, DS.planning_key_order(DS.freeze_hyperstate(s))))
            bp = DS.ExactAdaptiveBelief(model, first(ranked, min(particles, length(ranked))))
        end
        push!(v, maximum(car_reference_reward(model, bp, i) for i in 1:DS.N_ACTIONS))
    end
    return car_reference_reward(model, b, a) + car_reference_minimum(p, v, radius)
end

@testset "CAR-MCTS projected TV expectation" begin
    for (p, v) in (([0.1, 0.3, 0.6], [-1., 2., 5.]), ([0., 0.8, 0.2], [-50., -1., 1.]),
                   ([0.3, 0.7], [4., 4.]), ([1.], [-1.]))
        for radius in (0., 0.2, 0.7, 1.)
            @test CAR.tv_minimum(p, v, radius) ≈ car_reference_minimum(p, v, radius) atol=1e-12
        end
    end
    # A positive atom below floating-point range can still receive TV mass.
    @test CAR.tv_minimum([1., 0.], [0., -1.], 0.1, trues(2)) == -0.1
end

@testset "CAR-MCTS full-tree oracle and anytime certificates" begin
    model = DS.DroneSurveillancePOMDP(size=(1,3), region_B=DS.DSPos(1,3),
        camera=DS.KnownCamera(correct_probability=1.), obstacles=DS.DSPos[])
    belief = DS.ExactAdaptiveBelief(model)
    radius = 0.1
    oracle = [car_two_step_reference(model, belief, a, radius) for a in 1:DS.N_ACTIONS]
    # Insert every positive-probability observation for each action. All three
    # projected backups must then coincide with the independently solved RMDP.
    root = CAR.Node(model, belief, 2)
    for a in eachindex(oracle)
        pred = CAR.predict(model, belief, a)
        root.predictions[a] = pred
        for i in findall(>(0), pred.probabilities)
            o = POMDPs.observations(model)[i]
            root.children[a][i] = CAR.Node(model, CAR.condition(model, pred, a, o), 1)
        end
        CAR.backup!(root, a, radius)
        b = root.bounds[a]
        @test all(x -> isapprox(x, oracle[a]; atol=1e-12), (b.lower, b.projected, b.upper))
    end

    for budget in (0, 1, 3, 8, 80)
        p = CAR.CARPolicy(model; radius, horizon=2, budget, seed=4)
        result = CAR.search(p, belief)
        @test result.samples <= budget
        for (b, truth) in zip(result.bounds, oracle)
            @test b.lower <= truth + 1e-12 && truth <= b.upper + 1e-12
        end
        if result.certified
            @test result.lower > maximum(b.upper for b in result.bounds if b.action != result.action)
            @test result.action == argmax(oracle)
        else
            @test result.samples == budget
            @test result.projected == maximum(b.projected for b in result.bounds if !b.pruned)
        end
    end
    result = CAR.search(CAR.CARPolicy(model; budget=200), belief)
    @test result.certified && result.samples < 200
    @test any(b -> b.pruned, result.bounds)
    # A budget ending in the middle of a depth-three descent still backs up
    # its path. With one draw exactly one root action incorporates a child.
    partial = CAR.search(CAR.CARPolicy(model; horizon=4, budget=1), belief)
    @test partial.samples == 1 && !partial.certified
    @test count(b -> b.upper - b.lower < 6 - 1e-12, partial.bounds) == 1
end

@testset "CAR-MCTS top-K planning beliefs" begin
    model = DS.DroneSurveillancePOMDP(size=(2,2), obstacles=DS.DSPos[])
    belief = DS.ExactAdaptiveBelief(model)
    a = DS.ACTIONS_DICT[:forward]
    o = DS.DSObservation(3, 1, 1)
    prediction = CAR.predict(model, belief, a)
    full = CAR.condition(model, prediction, a, o)
    top = CAR.condition(model, prediction, a, o; particles=3)
    ranked = sort!(collect(values(full._logprobs)); rev=true)
    @test length(top) == 3 < length(full)
    @test all(full._logprobs[k] >= ranked[3] for k in keys(top._logprobs))
    @test sum(exp, values(top._logprobs)) ≈ 1
    @test all(isempty(s.increments) for s in keys(top._logprobs))
    @test POMDPs.update(CAR.CARPolicy(model; planning_particles=3).filter, belief, a, o)._logprobs ==
          full._logprobs

    radius = 0.1
    oracle = [car_two_step_reference(model, belief, a, radius; particles=3) for a in 1:DS.N_ACTIONS]
    options = (; horizon=2, budget=20, radius, seed=3)
    result = CAR.search(CAR.CARPolicy(model; options..., planning_particles=3), belief)
    @test result.certificate_model == :top_k_belief_mdp
    @test result == CAR.search(CAR.CARPolicy(model; options..., planning_particles=3), belief)
    @test all(b.lower <= q + 1e-12 && q <= b.upper + 1e-12 for (b, q) in zip(result.bounds, oracle))
    exact = CAR.search(CAR.CARPolicy(model; options...), belief)
    large = CAR.search(CAR.CARPolicy(model; options..., planning_particles=100), belief)
    @test exact.certificate_model == :exact_belief_mdp
    @test (exact.action, exact.bounds, exact.samples) == (large.action, large.bounds, large.samples)
    @test_throws ArgumentError CAR.CARPolicy(model; planning_particles=0)
end

@testset "Camera filtering, counts, faults and sparse rewards" begin
    model = DS.DroneSurveillancePOMDP(size=(1,2), obstacles=DS.DSPos[])
    belief = DS.ExactAdaptiveBelief(model)
    a = DS.ACTIONS_DICT[:forward]
    policy = CAR.CARPolicy(model; horizon=1, budget=8)
    win = CAR.search(policy, belief)
    @test win.action == a && win.certified && win.samples == 0
    @test win.lower ≈ 0.5
    @test win.upper == win.projected == win.lower
    # Active camera evidence rules out goal entry and preserves all stay/mode branches.
    bp = POMDPs.update(POMDPs.updater(policy), belief, a, first(DS.CAMERA_OBSERVATIONS))
    @test length(bp) == 7
    @test all(s.config == DS.initial_adaptive_state(model).config &&
              isempty(s.counts.increments) for (s, _) in bp)
    @test all(w ≈ 1/7 for (_, w) in bp)
    @test isempty(only(collect(belief))[1].counts.increments)
    # A noisy observation can support both stay and execute with different
    # likelihoods. Check the mass of each complete mode/count hypothesis.
    rotate = DS.ACTIONS_DICT[:rotate_clockwise]
    o = DS.DSObservation(3, 2, 3)
    after_rotation = POMDPs.update(policy.filter, belief, rotate, o)
    direct = [(sp, p * DS.Distributions.pdf(POMDPs.observation(model, rotate, sp), o))
              for (sp, p) in car_reference_transitions(model, DS.initial_adaptive_state(model), rotate)]
    evidence = sum(last, direct)
    @test length(after_rotation) == 14
    @test all(DS.Distributions.pdf(after_rotation, sp) ≈ w / evidence for (sp, w) in direct)
    @test CAR.predict(model, belief, rotate).probabilities[POMDPs.obsindex(model, o)] ≈ evidence
    terminal = POMDPs.update(POMDPs.updater(policy), belief, a, DS.TERMINAL_OBSERVATION)
    @test all(DS.is_goal(s) for (s, _) in terminal)
    @test_throws ArgumentError CAR.search(policy, terminal)
    absorbing = CAR.Node(model, terminal, 2)
    absorbing.predictions[a] = CAR.predict(model, terminal, a)
    i = POMDPs.obsindex(model, DS.TERMINAL_OBSERVATION)
    @test absorbing.predictions[a].probabilities[i] == 1
    @test (absorbing.bounds[a].lower, absorbing.bounds[a].upper) == (-1., 1.)
    absorbing.children[a][i] = CAR.Node(model, terminal, 1)
    CAR.backup!(absorbing, a, policy.radius)
    @test absorbing.bounds[a].lower == absorbing.bounds[a].upper == 0.
    # Distinct count snapshots give the same nominal rows, reward, and bounds.
    s = DS.initial_adaptive_state(model)
    k = DS.CountKey(model, s.config, s.mode, a, s.config, s.mode)
    prior = DS.ExactAdaptiveBelief(model, DS.adaptive_state(model, s.config, s.mode,
                                                          DS.DirichletCounts(Dict(k=>28))))
    @test CAR.stage_rewards(model, prior) == CAR.stage_rewards(model, belief)
    for action in 1:DS.N_ACTIONS
        base_prediction = CAR.predict(model, belief, action)
        biased_prediction = CAR.predict(model, prior, action)
        @test biased_prediction.probabilities ≈ base_prediction.probabilities
        @test biased_prediction.supported == base_prediction.supported
        @test all(h.increments == (k=>28,) for h in keys(biased_prediction.prior._logprobs))
    end
    repeat_belief = POMDPs.update(policy.filter, prior, a, o)
    repeat_belief = POMDPs.update(policy.filter, repeat_belief, a, o)
    @test all(s.counts.increments == Dict(k=>28) for (s, _) in repeat_belief)
    biased = CAR.search(CAR.CARPolicy(model), prior)
    baseline = CAR.search(CAR.CARPolicy(model), belief)
    @test (biased.action, biased.certified, biased.samples) == (baseline.action, baseline.certified, baseline.samples)
    for (actual, expected) in zip(biased.bounds, baseline.bounds)
        @test actual.pruned == expected.pruned
        @test actual.projected ≈ expected.projected atol=1e-12
        @test actual.lower ≈ expected.lower atol=1e-12
        @test actual.upper ≈ expected.upper atol=1e-12
    end

    goal = CAR.simulate_car_mcts(policy; H=1, N_f=0)
    @test (goal.reason, goal.total_reward) == (:goal, 1.)
    fault = CAR.simulate_car_mcts(policy; H=1, N_f=1, fault_steps=[1], fault_actions=[a])
    @test (fault.reason, fault.total_reward) == (:horizon, 0.)
    @test only(fault.history).fault_event.action == a
    @test only(fault.decisions).action == only(goal.decisions).action
    @test all(isempty(s.counts.increments) for (s, _) in fault.final_belief)
    @test sum(values(fault.final_state.counts.increments)) == 1
    # Different hidden truth at execution, identical input belief at planning.
    reversed = DS.adaptive_state(model, DS.DSState(model.region_A, 180))
    crash = CAR.simulate_car_mcts(policy; H=1, N_f=0, initial_state=reversed)
    @test (crash.reason, crash.total_reward) == (:collision, -1.)
    tied_model = DS.DroneSurveillancePOMDP(size=(3,3), region_A=DS.DSPos(2,2),
                                           obstacles=DS.DSPos[])
    tie = CAR.search(CAR.CARPolicy(tied_model; horizon=1), DS.ExactAdaptiveBelief(tied_model))
    @test !tie.certified && tie.samples == 0 && tie.lower == tie.upper == 0.
end

include(joinpath(@__DIR__, "..", "examples", "run_car_mcts.jl"))
if !isdefined(@__MODULE__, :render_saved_adaptive_artifacts)
    push!(LOAD_PATH, @__DIR__)
    include(joinpath(@__DIR__, "..", "examples", "render_adaptive_log.jl"))
end

@testset "CAR-MCTS TOML runner" begin
    mktempdir() do dir
        path = joinpath(dir, "experiment.toml")
        write(path, """
            [experiment]
            episodes = 2
            [planning]
            lookahead = 1
            budget = 5
            radius = 0.2
            seed = 10
            particles = 3
            [filtering]
            particles = "exact"
            [simulation]
            episode_horizon = 1
            seed = 20
            [faults]
            max_faults = 1
            steps = [1]
            actions = [1]
            [model]
            size = [1, 2]
            [output]
            directory = "animations"
            generate_gif = true
            """)
        io = IOBuffer()
        progress_io = IOBuffer()
        run_car_mcts_cli(["--config", path]; io, progress_io)
        progress = String(take!(progress_io))
        @test occursin("Starting CAR-MCTS episode 1/2", progress)
        @test occursin("CAR-MCTS step 1/1 | action forward | draws 0/5", progress)
        @test occursin("Rendering CAR-MCTS episode 2/2 images", progress)
        rows = split(chomp(String(take!(io))), '\n')
        @test length(rows) == 3
        root = joinpath(dir, "animations")
        dirs = readdir(root; join=true)
        @test length(dirs) == 2
        for d in dirs
            @test readdir(d) == ["console.log", "drone_steps.gif", "episode.jsonl", "rewards.csv",
                                "rewards.svg", "steps", "timing.json"]
            open(joinpath(d, "drone_steps.gif")) do file
                @test String(read(file, 6)) == "GIF89a"
            end
            images = readdir(joinpath(d, "steps"); join=true)
            @test basename.(images) == ["step_0001.jpg", "step_0002.jpg"]
            @test all(path -> open(f -> read(f, 3), path) == UInt8[0xff, 0xd8, 0xff], images)
            @test readlines(joinpath(d, "rewards.csv")) == ["step,reward", "1,0.0"]
            @test JSON.parsefile(joinpath(d, "timing.json"))["steps"] == 1
            @test occursin("certified true", read(joinpath(d, "console.log"), String))
            events = JSON.parse.(readlines(joinpath(d, "episode.jsonl")))
            @test first(events)["planning_mode"] == "car_mcts"
            @test first(events)["nominal_transition"] == "uniform_feasible_successors"
            @test first(events)["uncertainty"] == "total_variation"
            @test first(events)["parameter_learning"] == false
            @test first(events)["planning_particles"] == 3
            @test last(events)["event"] == "stop"
            decision = only(e for e in events if e["event"] == "decision")
            @test decision["certified"] && decision["samples"] == 0
            @test length(decision["candidates"]) == 6
            @test all(c -> c["lower_bound"] <= c["value"] <= c["upper_bound"], decision["candidates"])
            @test only(e for e in events if e["event"] == "belief_update")["posterior"]["size"] > 0
        end
        replay = render_saved_adaptive_artifacts(joinpath(first(dirs), "episode.jsonl");
            generate_gif=false, jpg_directory=joinpath(dir, "replayed"))
        @test read.(replay.jpg_paths) == read.(readdir(joinpath(first(dirs), "steps"); join=true))
        for i in 1:2
            columns = split(rows[i+1], ',')
            @test columns[1:13] == string.([i, 19+i, 9+i, 1, 5,
                0.2, "exact", "horizon", 1, 0.0, 1, 1, 0])
            @test columns[end] == "3"
        end
        write(path, replace(read(path, String), "generate_gif = true" => "generate_gif = false"))
        run_car_mcts_cli(["--episodes=1", "--config=$path", "--budget=0", "--planning-particles=exact"];
                         io, progress_io=nothing)
        rows = split(chomp(String(take!(io))), '\n')
        @test length(rows) == 2
        @test split(rows[2], ',')[5] == "0"
        @test split(rows[2], ',')[end] == "exact"
        no_images = only(setdiff(readdir(root; join=true), dirs))
        @test readdir(no_images) == ["console.log", "episode.jsonl", "rewards.csv", "rewards.svg", "timing.json"]
        write(path, "[planning]\nbudgte = 10\n")
        @test_throws ArgumentError load_car_mcts_config(path)
    end
end
