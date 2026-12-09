using Test
# Standalone --project=. runs also need the replay script's test-only JSON dependency.
push!(LOAD_PATH,@__DIR__)
if !isdefined(@__MODULE__, :render_saved_adaptive_artifacts)
    include(joinpath(@__DIR__,"..","examples","render_adaptive_log.jl"))
end
if !isdefined(@__MODULE__, :run_adaptive_example)
    include(joinpath(@__DIR__,"..","examples","run_adaptive.jl"))
end
if !isdefined(@__MODULE__, :run_bar_pomcp_example)
    include(joinpath(@__DIR__,"..","examples","run_bar_pomcp.jl"))
end

@testset "BAR-POMCP episode files and recorded action values" begin
    mktempdir() do root
        config_path = joinpath(root, "bar_pomcp.toml")
        write(config_path, """
            [planning]
            lookahead = 1
            simulations = 24

            [simulation]
            episode_horizon = 1

            [timing]
            profile_components = true

            [output]
            directory = "runs"
            """)
        terminal = IOBuffer()
        result = run_bar_pomcp_example(config_path; io=terminal)
        @test dirname(result.output_directory) == joinpath(root, "runs")
        @test result.steps == 1
        @test all(isfile, (result.gif_path, result.log_path, result.reward_csv_path,
            result.reward_chart_path, result.timing_path, result.console_log_path))
        @test length(result.jpg_paths) == 2
        @test all(path -> open(f -> read(f,3),path) == UInt8[0xff,0xd8,0xff], result.jpg_paths)
        @test readlines(result.reward_csv_path) == ["step,reward", "1,$(only(result.history).r)"]
        console = read(result.console_log_path,String)
        @test console == String(take!(terminal))
        @test first(findfirst("Saved console log", console)) < first(findfirst("BAR-POMCP component timings", console))
        timing = JSON.parsefile(result.timing_path)
        components = Dict(entry["component"] => entry for entry in timing["components"])
        @test components["search"]["calls"] == components["exact_posterior"]["calls"] == 1
        @test result.simulations_completed == components["simulate"]["calls"] == components["root_sample"]["calls"] == 24
        @test components["backup"]["calls"] == components["tree_step"]["calls"] == 24
        @test components["rollout"]["calls"] > 0
        @test components["row_lookup"]["calls"] == components["tree_step"]["calls"] + components["rollout_step"]["calls"]
        @test all(isfinite(entry["wall_seconds"]) && entry["wall_seconds"] >= 0 for entry in values(components))

        events = JSON.parse.(readlines(result.log_path))
        config = only(e for e in events if e["event"] == "configuration")
        @test config["rewards"] == Dict("collision"=>-1.0, "ordinary"=>0.0, "goal"=>1.0)
        @test only(e for e in events if e["event"] == "physical_transition")["reward"] ==
            only(result.history).r
        @test last(events)["total_reward"] == result.total_reward
        decision = only(saved_action_value_decisions(events))
        @test decision.action == only(result.history).a
        @test decision.action_values == only(result.history).decision.action_values
        @test length(decision.action_values) == 6
        replay = render_saved_adaptive_artifacts(result.log_path; generate_gif=false,
            jpg_directory=joinpath(root, "replayed"))
        @test read.(replay.jpg_paths) == read.(result.jpg_paths)
    end
end

@testset "Episode debugging logs and step media" begin
    mktempdir() do root
        terminal = IOBuffer()
        args = ["42","8",root,"2","--lookahead","1","--particles","128","--fault_time_step","5","--fault_type","1"]
        result = run_adaptive_example(args;io=terminal,warmup=false)
        console = read(result.console_log_path,String)
        @test console == String(take!(terminal))
        @test count("simulator truth BEFORE action",console) == result.steps == 8
        @test count("belief available actions:",console) == result.steps
        @test occursin("belief poses BEFORE action",console)
        @test occursin("boundary risk: 2 (backward)",console)
        @test !occursin("boundary veto:",console)
        @test occursin("log_probability=",console)
        events = JSON.parse.(readlines(result.log_path))
        seventh = only(filter(e -> e["event"] == "decision" && e["step"] == 7,events))
        truth = only(filter(e -> e["event"] == "physical_transition" && e["step"] == 7,events))["simulator_truth"]
        @test seventh["available_actions"] == collect(1:6)
        source_pose = result.history[7].s.config
        @test truth["source"] == Dict("position"=>collect(source_pose.quad),"heading"=>source_pose.heading)
        @test truth["source_available_actions"] == collect(1:6)
        # On step 2 the belief is north-facing, so Backward exits at y=1.
        second = only(filter(e -> e["event"] == "decision" && e["step"] == 2,events))
        backward = only(filter(b -> b["action"] == 2,second["boundary_risks"]))
        configurations = second["prior"]["configurations"]
        @test all(c["heading"] == 0 for c in configurations)
        south_edge_mass = sum(c["probability"] for c in configurations if c["position"][2] == 1)
        @test backward["outward_probability"] ≈ south_edge_mass
        @test 0 < south_edge_mass < 1
        @test all(e["available_actions"] == collect(1:6) && length(e["candidates"]) == 6
                  for e in events if e["event"] == "decision")
        @test all(haskey(c,"available_actions") for c in seventh["prior"]["configurations"])
        @test basename(result.gif_path) == "drone_steps.gif"
        @test !ispath(joinpath(result.output_directory,"drone.gif"))
        @test basename(result.jpg_directory) == "steps"
        @test length(result.jpg_paths) == result.steps + 1
        @test basename(first(result.jpg_paths)) == "step_0001.jpg"
        @test !ispath(joinpath(result.jpg_directory,"step_0000.jpg"))
        @test basename(last(result.jpg_paths)) == "step_0009.jpg"
        @test all(open(f -> read(f,3),path) == UInt8[0xff,0xd8,0xff] for path in result.jpg_paths)
        probe = JSON.parse(join(FFMPEG.exe(`-v error -count_frames -select_streams v:0
            -show_entries stream=nb_read_frames,width,height -of json $(result.gif_path)`;
            command=FFMPEG.ffprobe,collect=true),"\n"))
        @test only(probe["streams"])["nb_read_frames"] == "9"
        @test only(probe["streams"])["width"] == 1800
        @test only(probe["streams"])["height"] == 1000
        @test first(findfirst("Saved computation timing:",console)) < first(findfirst("Saved visualization",console))
        @test !ispath(joinpath(result.output_directory,"action_values.gif"))
        @test !ispath(joinpath(result.output_directory,"action_values"))
        chart_decisions = saved_action_value_decisions(events)
        @test all(r.decision.action_values == d.action_values for (r,d) in zip(result.history,chart_decisions))
        limits = action_value_chart_limits(chart_decisions)
        @test limits[1] <= minimum(c.value for d in chart_decisions for c in d.action_values)
        @test limits[2] >= maximum(c.value for d in chart_decisions for c in d.action_values)
        frames = adaptive_artifact_frames(result.history;
            initial_state=DroneSurveillanceAdaptive.initial_adaptive_state(result.pomdp))
        @test length(frames) == result.steps + 1
        @test last(frames).s == result.final_state
        for (frame,event) in zip(frames,filter(e -> e["event"] == "physical_transition",events))
            @test frame.s.mode == Tuple(Bool.(event["simulator_truth"]["source_mode"]))
        end
        @test last(frames).s.mode == Tuple(Bool.(last(filter(e ->
            e["event"] == "physical_transition",events))["simulator_truth"]["next_mode"]))
        chart_svg = IOBuffer()
        Compose.draw(Compose.SVG(chart_svg,1100 * Compose.px,720 * Compose.px),
            render_action_value_chart(chart_decisions[7],limits))
        chart_text = String(take!(chart_svg))
        @test all(occursin(s,chart_text) for s in ("Step 7","Forward","Backward","Left","Right","CW","CCW","Chosen"))
        @test occursin(string(round(seventh["candidates"][4]["value"];digits=6)),chart_text)

        # Step 4 must depict (1,4) before moving forward to (1,5).
        # Compare the encoded pixels with an independently rendered known source pose.
        expected_png = joinpath(root,"expected_step4.png")
        expected_jpg = joinpath(root,"expected_step4.jpg")
        expected_pose = DroneSurveillanceAdaptive.adaptive_state(result.pomdp,
            DroneSurveillanceAdaptive.DSState((1,4),0),DroneSurveillanceAdaptive.NOMINAL_MODE)
        Compose.draw(Compose.PNG(expected_png,1800 * Compose.px,1000 * Compose.px),
            render_adaptive_figure(result.pomdp,
                (;t=4,s=expected_pose,phase=:before_action,decision=chart_decisions[4]),limits))
        FFMPEG.ffmpeg_exe(`-v error -nostdin -n -i $expected_png -frames:v 1
            -q:v 2 -pix_fmt yuvj420p $expected_jpg`)
        @test read(result.jpg_paths[4]) == read(expected_jpg)
        svg = IOBuffer()
        Compose.draw(Compose.SVG(svg,800 * Compose.px,800 * Compose.px),
            render(result.pomdp,(;t=4,s=expected_pose,phase=:before_action)))
        title = String(take!(svg))
        @test occursin("Step 4",title) && !occursin("before action",title)

        # Replay must reconstruct exactly the same labelled frames from saved poses.
        before = read(result.log_path)
        replay = render_saved_adaptive_artifacts(result.log_path;
            filename=joinpath(root,"replay.gif"),jpg_directory=joinpath(root,"replay_steps"))
        @test read(result.log_path) == before
        @test read(replay.gif_path) == read(result.gif_path)
        @test all(read(a) == read(b) for (a,b) in zip(replay.jpg_paths,result.jpg_paths))
        @test length(replay.jpg_paths) == length(result.jpg_paths)
        chart_only = render_saved_action_value_artifacts(result.log_path;
            filename=joinpath(root,"chart_only.gif"),jpg_directory=joinpath(root,"chart_only"))
        @test isfile(chart_only.gif_path) && length(chart_only.jpg_paths) == result.steps
        @test read(result.log_path) == before
        @test_throws ArgumentError render_saved_adaptive_artifacts(result.log_path;
            generate_gif=false,jpg_directory=result.jpg_directory)
        @test_throws ArgumentError render_saved_adaptive_artifacts(result.log_path;
            filename=result.gif_path,generate_jpgs=false)

        # Headless and JPEG-only calls still persist console diagnostics.
        short = ["42","1",root,"0","--lookahead","1"]
        headless = run_adaptive_example(short;io=nothing,generate_gif=false,warmup=false)
        @test isfile(headless.console_log_path)
        @test headless.gif_path === headless.jpg_directory === nothing
        @test isempty(headless.jpg_paths)
        stills = run_adaptive_example(short;io=nothing,generate_gif=false,generate_jpgs=true,warmup=false)
        @test stills.gif_path === nothing && length(stills.jpg_paths) == 2
        @test isempty(filter(f -> endswith(f,".gif"),readdir(stills.output_directory)))
        empty = run_adaptive_example(["42","0",root];io=nothing,warmup=false)
        @test empty.steps == 0 && empty.gif_path === nothing
        @test length(empty.jpg_paths) == 1 && isfile(only(empty.jpg_paths))
        positive = [(;t=1,action=4,action_values=[(;action=1,value=-100.0),(;action=4,value=100.0)])]
        @test action_value_chart_limits(positive) == (-100.0,100.0)
        @test_throws ArgumentError action_value_chart_limits([(;t=1,action=1,action_values=[(;action=1,value=NaN)])])
        @test_throws ArgumentError action_value_chart_limits([(;t=2,action=1,action_values=[(;action=1,value=-1.0)])])
    end
end

@testset "Final goal frame and current fault flags" begin
    DS = DroneSurveillanceAdaptive
    p = DS.DroneSurveillancePOMDP(size=(2,2),region_A=DS.DSPos(1,1),
        region_B=DS.DSPos(1,2),obstacles=DS.DSPos[])
    s = DS.initial_adaptive_state(p)
    # A fault introduced by the last transition must appear only in the final frame.
    mode = (false,true,false,false,false,false)
    goal = DS.adaptive_state(p,DS.DSState((1,2),0),mode)
    values = [(;action=a,value=Float64(a-4)) for a in 1:6]
    history = [(;t=1,s,sp=goal,a=1,decision=(;action_values=values))]
    frames = adaptive_artifact_frames(history;initial_state=s)
    @test length(frames) == 2
    @test first(frames).s == s && first(frames).s.mode == DS.NOMINAL_MODE
    @test last(frames).t == 2 && last(frames).phase == :final
    @test last(frames).s == goal && DS.is_goal(last(frames).s)
    @test last(frames).s.config.quad == p.region_B
    @test last(frames).decision == first(frames).decision
    limits = action_value_chart_limits([first(frames).decision])
    svg_text(scene) = begin
        io = IOBuffer()
        Compose.draw(Compose.SVG(io,1800 * Compose.px,1000 * Compose.px),scene)
        String(take!(io))
    end
    initial_svg = svg_text(render_adaptive_figure(p,first(frames),limits))
    final_svg = svg_text(render_adaptive_figure(p,last(frames),limits))
    @test !occursin("Fault flagged",initial_svg)
    @test !occursin("Before action",initial_svg)
    @test occursin("Final state",final_svg) && occursin("after action 1",final_svg)
    @test occursin("Goal reached",final_svg) && occursin("Last decision 1",final_svg)
    @test count("Fault flagged",final_svg) == 1
    @test count("Nominal",final_svg) == 5
    @test all(occursin(label,final_svg) for label in ("Forward","Backward","Left","Right","CW","CCW"))
    # The actual goal pose must still contain the drone's yellow nose.
    @test occursin("#FFFF00",uppercase(final_svg))
    mktempdir() do root
        artifacts = save_adaptive_artifacts(p,history;
            filename=joinpath(root,"goal.gif"),jpg_directory=joinpath(root,"steps"))
        @test length(artifacts.jpg_paths) == 2
        probe = JSON.parse(join(FFMPEG.exe(`-v error -count_frames -select_streams v:0
            -show_entries stream=nb_read_frames -of json $(artifacts.gif_path)`;
            command=FFMPEG.ffprobe,collect=true),"\n"))
        @test only(probe["streams"])["nb_read_frames"] == "2"
        expected_png = joinpath(root,"final.png")
        expected_jpg = joinpath(root,"final.jpg")
        Compose.draw(Compose.PNG(expected_png,1800 * Compose.px,1000 * Compose.px),
            render_adaptive_figure(p,last(frames),limits))
        FFMPEG.ffmpeg_exe(`-v error -nostdin -n -i $expected_png -frames:v 1
            -q:v 2 -pix_fmt yuvj420p $expected_jpg`)
        @test read(last(artifacts.jpg_paths)) == read(expected_jpg)
    end
    # Horizon/unsafe endings use their recorded state, never a fabricated goal pose.
    unsafe = DS.adaptive_state(p,DS.UNSAFE_CONFIG,mode)
    for destination in (s,unsafe)
        history = [(;t=1,s,sp=destination,a=1,decision=(;action_values=values))]
        last_frame = last(adaptive_artifact_frames(history;initial_state=s))
        @test last_frame.s == destination
        @test !occursin("Goal reached",svg_text(render_adaptive_figure(p,last_frame,limits)))
    end
end
