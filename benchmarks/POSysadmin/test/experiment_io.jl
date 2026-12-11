seconds_since(started) = (time_ns() - started) / 1e9
const WARMUP_HEADER = "evaluation_seed,trajectory,step,action,observation"

function write_event(io, event; fields...)
    isnothing(io) && return
    episode_json(io, (; event, fields...))
    println(io)
end

function write_json_file(path, payload)
    open(path, "w") do io
        episode_json(io, payload)
        println(io)
    end
end
