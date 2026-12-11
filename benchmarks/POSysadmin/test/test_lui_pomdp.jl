using Test
using POMDPs
using POMDPTools: weighted_iterator
using Random: MersenneTwister
using TOML

include("run_lui_pomdp.jl")
using .POSysadminLUIExperiment: run_lui_pomdp_experiment
using .POSysadminLUIExperiment.POSysadmin: SysAdminPOMDP
using .POSysadminLUIExperiment.POSysadminLUIPOMDP
import .POSysadminLUIExperiment.POSysadminLUIPOMDP as LUI

@testset "LUI support and successor reward backups" begin
    for topology in (:linear, :independent)
        model = SysAdminPOMDP(3, topology)
        graph = SysAdminLUIModel(model)
        for s in states(model), a in actions(model)
            ai, si = actionindex(model, a), stateindex(model, s)
            expected = [stateindex(model, sp) for (sp, p) in weighted_iterator(transition(model, s, a)) if p > 0]
            @test graph.destinations[ai, si] == expected
            @test graph.nominal_priors[ai, si] ≈ fill(1 / length(expected), length(expected))
        end
        @test graph.priors[1, 1].lower == graph.priors[1, 1].upper == [1.0]
    end
    @test_throws ArgumentError SysAdminLUIModel(SysAdminPOMDP(3, :linear); options=LUIOptions(epsilon=0.2))

    model = SysAdminPOMDP(1, :linear; discount=0.75)
    graph = SysAdminLUIModel(model; options=LUIOptions(epsilon=0.1))
    learner = SysAdminLUILearner(graph; horizon=2)
    @test learner.robust[:, :, 1] ≈ [0.0 0.1; -0.9 -0.9]
    @test learner.optimistic[:, :, 1] ≈ [0.0 0.9; -0.1 -0.1]
    robust_healthy = 0.1 * (1 + 0.75 * 0.1)
    optimistic_healthy = 0.9 * (1 + 0.75 * 0.9)
    @test learner.robust[:, :, 2] ≈ [0.0 robust_healthy; robust_healthy-1 robust_healthy-1]
    @test learner.optimistic[:, :, 2] ≈ [0.0 optimistic_healthy; optimistic_healthy-1 optimistic_healthy-1]
    decision = lui_decision(learner, [0.6, 0.4]; limit=1)
    @test decision.action == 0
    @test getproperty.(decision.action_results, :value) ≈ [0.04, -0.9]
end

@testset "LUI filtering and complete latent paths" begin
    model = SysAdminPOMDP(1, :independent)
    learner = SysAdminLUILearner(SysAdminLUIModel(model); horizon=2)
    updater = lui_updater(learner)
    initial = initialize_belief(updater, initialstate(model))
    actions_taken = [0, 1]
    first_posterior = update(updater, initial, 0, 0)
    final_posterior = update(updater, first_posterior, 1, 1)

    # Both issued actions allow two successors here, each with nominal probability 1/2.
    first_weights = [0.5 * pdf(observation(model, 0, sp), 0) for sp in states(model)]
    paths = [first_weights[s1 + 1] * 0.5 * pdf(observation(model, 1, s2), 1)
             for s1 in states(model), s2 in states(model)]
    paths ./= sum(paths)
    @test initial == [0.0, 1.0]
    @test first_posterior ≈ first_weights / sum(first_weights)
    @test final_posterior ≈ vec(sum(paths; dims=1))

    estimator = learner.estimator
    rng = MersenneTwister(23)
    draws = zeros(Int, size(paths))
    for _ in 1:5000
        LUI.collect_trajectory!(estimator, [initial, first_posterior, final_posterior], actions_taken, rng)
        s1 = findfirst(==(1), estimator.pending[CartesianIndex(1, 2)])
        s2 = findfirst(==(1), estimator.pending[CartesianIndex(2, s1)])
        draws[s1, s2] += 1
        empty!(estimator.pending)
    end
    @test maximum(abs.(draws / sum(draws) - paths)) < 0.025

    LUI.collect_trajectory!(estimator, [[1.0, 0.0], [1.0, 0.0]], [0], rng)
    @test isempty(estimator.pending)
    @test_throws ArgumentError LUI.collect_trajectory!(estimator, [initial], [0], rng)
end

@testset "LUI doubling, final flush, and trial isolation" begin
    model = SysAdminPOMDP(1, :independent)
    graph = SysAdminLUIModel(model)
    learner = SysAdminLUILearner(graph; horizon=1)
    key = CartesianIndex(1, 2)
    checkpoints = Tuple{Int,Int,Bool}[]
    thresholds_reached = Bool[]
    on_checkpoint(current) = push!(checkpoints, (current.trajectories,
        get(current.estimator.visits, key, 0), isempty(current.estimator.pending)))
    on_trajectory(_) = push!(thresholds_reached, LUI.epoch_ready(learner.estimator))
    learn!(learner; trajectories=3, seed=11, planner_seed=12, on_checkpoint, on_trajectory) do current, _, _
        updater = lui_updater(current)
        initial = initialize_belief(updater, initialstate(model))
        # A one-step ping always increments the same uncertain row. After two
        # commits, the third increment gets published only by the final flush.
        posterior = update(updater, initial, 0, 1)
        return (; beliefs=[initial, posterior], actions=[0], steps=1, total_reward=1.0, discounted_reward=1.0)
    end
    @test thresholds_reached == [true, true, false]
    @test checkpoints == [(0, 0, true), (1, 1, true), (2, 2, true), (3, 3, true)]
    @test learner.epochs == 3
    @test learner.estimator.rows[key].strength == (8, 13)
    @test learner.estimator.nominal[key] ≈ LUI.nominal_row(learner.estimator.rows[key])
    fresh = SysAdminLUILearner(graph; horizon=1)
    @test fresh.estimator.rows[key].strength == (5, 10)
    @test isempty(fresh.estimator.visits)
end

function csv_rows(path)
    header, rows... = readlines(path)
    return [Dict(zip(split(header, ','), split(row, ','))) for row in rows]
end

@testset "Seeded POSysadmin LUI benchmark artifacts" begin
    mktempdir() do directory
        for topology in (:independent, :linear), training in (0, 3)
            path = joinpath(directory, "fixture.toml")
            write(path, """
                [model]
                topology = "$topology"
                [experiment]
                trials = 2
                steps = 4
                output_directory = "output"
                [planning]
                lookahead = 2
                [learning]
                trajectories = $training
                """)
            batch = run_lui_pomdp_experiment(path; io=devnull)
            episodes = csv_rows(batch.episodes_path)
            @test getindex.(episodes, "simulation_seed") == ["42", "43"]
            @test getindex.(episodes, "training_steps") == fill(string(4 * training), 2)
            @test read(joinpath(batch.directory, "config.toml")) == read(path)
            summary = only(csv_rows(batch.summary_path))
            @test parse(Float64, summary["mean_planning_seconds_per_step"]) ≈
                  sum(e -> parse(Float64, e["planning_seconds"]), episodes) / 8
            for episode in episodes
                folder = joinpath(batch.directory, episode["run_folder"])
                start, events... = readlines(joinpath(folder, "episode.jsonl"))
                @test occursin("\"planner\":\"LUI-POMDP\"", start)
                @test occursin("\"trajectories\":$training", start)
                @test [parse(Int, match(r"\"lookahead\":(\d+)", event)[1]) for event in events[1:end-1]] == [2, 2, 2, 1]
                rewards = [parse(Float64, match(r"\"reward\":(-?[\d.]+)", event)[1]) for event in events[1:end-1]]
                @test parse(Float64, episode["total_reward"]) == sum(rewards)
                @test parse(Float64, episode["discounted_reward"]) ≈ sum(0.95^(i-1) * r for (i, r) in enumerate(rewards))
                @test length(csv_rows(joinpath(folder, "training_trajectories.csv"))) == training
                warmup = csv_rows(joinpath(folder, "warmup.csv"))
                @test length(warmup) == 4 * training
                @test all(row["evaluation_seed"] == episode["simulation_seed"] for row in warmup)
                @test parse.(Int, getindex.(warmup, "trajectory")) == repeat(1:training; inner=4)
                @test parse.(Int, getindex.(warmup, "step")) == repeat(1:4; outer=training)
                curve = csv_rows(joinpath(folder, "learning_curve.csv"))
                @test first(curve)["training_trajectories"] == "0"
                @test last(curve)["training_trajectories"] == string(training)
                @test last(curve)["discounted_reward"] == episode["discounted_reward"]
                @test parse(Float64, last(curve)["mdp_robust_value"]) <= parse(Float64, last(curve)["mdp_optimistic_value"])
                intervals = read(joinpath(folder, "learned_intervals.json"), String)
                @test occursin("\"learned_rows\":[]", intervals) == iszero(training)
                @test occursin("\"checkpoint_evaluation_seconds\"", read(joinpath(folder, "timing.json"), String))
            end
            if topology === :linear && training > 0
                replay = run_lui_pomdp_experiment(path; io=devnull)
                @test getindex.(csv_rows(replay.episodes_path), "discounted_reward") ==
                      getindex.(episodes, "discounted_reward")
                for episode in episodes
                    relative_path = joinpath(episode["run_folder"], "learned_intervals.json")
                    @test read(joinpath(replay.directory, relative_path)) == read(joinpath(batch.directory, relative_path))
                    warmup_path = joinpath(episode["run_folder"], "warmup.csv")
                    @test read(joinpath(replay.directory, warmup_path)) == read(joinpath(batch.directory, warmup_path))
                end
            end
        end
    end
end

include("run_bar_pomcp.jl")

@testset "BAR and LUI use the same warm-up replay" begin
    mktempdir() do directory
        lui_path = joinpath(directory, "lui.toml")
        bar_path = joinpath(directory, "bar.toml")
        experiment = Dict("steps" => 3, "output_directory" => "output", "simulation_seed" => 51)
        model = Dict("machines" => 1, "topology" => "linear")
        open(lui_path, "w") do io
            TOML.print(io, Dict("model" => model, "experiment" => merge(experiment, Dict("trials" => 2)),
                "learning" => Dict("trajectories" => 2)))
        end
        source = run_lui_pomdp_experiment(lui_path; io=devnull)
        open(bar_path, "w") do io
            TOML.print(io, Dict("model" => model, "experiment" => merge(experiment, Dict("simulation_seed" => 52)),
                "planning" => Dict("simulations" => 8),
                "learning" => Dict("trajectories" => 2, "data_directory" => relpath(source.directory, directory))))
        end
        batch = POSysadminBARExperiment.run_bar_pomcp_experiment(bar_path; io=devnull)
        result = only(csv_rows(batch.episodes_path))
        @test result["simulation_seed"] == "52"
        @test result["training_trajectories"] == "2"
        @test result["training_steps"] == "6"
        @test parse(Float64, result["training_seconds"]) > 0
        log = readlines(joinpath(batch.directory, result["run_folder"], "episode.jsonl"))
        @test occursin("\"prior\":\"warmup\"", first(log))
        @test occursin("\"belief_size\":1", log[2])
        data = joinpath(source.directory, "trial_0002", "warmup.csv")
        bar_model = POSysadminBARExperiment.SysAdminPOMDP(1, :linear)
        @test_throws ArgumentError POSysadminBARExperiment.read_warmup(data, bar_model, 51, 2, 3)
        @test_throws ArgumentError POSysadminBARExperiment.read_warmup(data, bar_model, 52, 3, 3)
    end
end
