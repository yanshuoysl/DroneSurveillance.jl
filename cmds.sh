cd /home/ysl/DroneSurveillance.jl

################## BAR-POMDP
julia --project=. examples/run_adaptive.jl --config config/bar_pomdp.toml

julia --project=. examples/run_adaptive_episode.jl --config config/bar_pomdp_episode.toml

################## BAR-POMCP
julia --project=. examples/run_bar_pomcp.jl --config config/bar_pomcp.toml

julia --project=. examples/run_bar_pomdp_episode.jl --config config/bar_pomcp_episode.toml

################## BA-POMCP
julia --project=. examples/run_r_ba_pomcp.jl --config config/r_ba_pomcp.toml

julia --project=. examples/run_r_ba_pomdp_episode.jl --config config/r_ba_pomcp_episode.toml

