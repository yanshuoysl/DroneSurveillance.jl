if !isdefined(@__MODULE__, :AdaptiveEpisodeConsole)
    """Stream an episode's console output to disk and optionally to the caller."""
    struct AdaptiveEpisodeConsole <: IO
        file::IO
        mirror::Union{Nothing,IO}
    end
end
function Base.unsafe_write(io::AdaptiveEpisodeConsole, p::Ptr{UInt8}, n::UInt)
    written = Base.unsafe_write(io.file,p,n)
    io.mirror === nothing || Base.unsafe_write(io.mirror,p,n)
    return written
end
function Base.write(io::AdaptiveEpisodeConsole, byte::UInt8)
    written = write(io.file,byte)
    io.mirror === nothing || write(io.mirror,byte)
    return written
end
function Base.flush(io::AdaptiveEpisodeConsole)
    flush(io.file)
    io.mirror === nothing || flush(io.mirror)
    return nothing
end

function load_adaptive_renderer(generate_gif, generate_jpgs)
    if (generate_gif || generate_jpgs) && !isdefined(@__MODULE__, :save_adaptive_artifacts)
        include(joinpath(@__DIR__, "adaptive_artifacts.jl"))
    end
end

function save_adaptive_output(pomdp, result, directory, console; generate_gif, generate_jpgs,
                              warmup_completed=false, warmup_report=nothing)
    DS = DroneSurveillanceAdaptive
    console_log_path = joinpath(directory,"console.log")
    timing_path = joinpath(directory,"timing.json")
    timing = (;result.timing...,warmup_completed,warmup=warmup_report,
        julia_version=string(VERSION))
    open(timing_path,"w") do file
        DS.episode_json(file,timing)
        println(file)
    end
    println(console,"Saved log: ",result.log_path,"\nSaved rewards: ",result.reward_csv_path,
        "\nSaved reward chart: ",result.reward_chart_path)
    println(console,"Saved computation timing: ",timing_path)
    artifacts = if generate_gif || generate_jpgs
        Base.invokelatest(() -> save_adaptive_artifacts(pomdp,result.history;
            filename=joinpath(directory,"drone_steps.gif"),
            jpg_directory=joinpath(directory,"steps"),generate_gif,generate_jpgs))
    else
        (;gif_path=nothing,jpg_directory=nothing,jpg_paths=String[])
    end
    artifacts.gif_path === nothing || println(console,"Saved visualization to ",artifacts.gif_path)
    artifacts.jpg_directory === nothing || println(console,"Saved ",length(artifacts.jpg_paths),
        " step JPGs to ",artifacts.jpg_directory)
    generate_gif && isempty(result.history) && println(console,"No actions executed; GIF skipped.")
    println(console,"Saved console log: ",console_log_path)
    flush(console)
    return (; timing, timing_path, console_log_path, artifacts...)
end
