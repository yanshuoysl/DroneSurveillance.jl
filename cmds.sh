cd /home/ysl/DroneSurveillance.jl

################## BAR-POMDP
julia --project=. examples/run_adaptive.jl --config config/bar_pomdp.toml

julia --project=. examples/run_adaptive_episode.jl --config config/bar_pomdp_episode.toml

################## BAR-POMCP
julia --project=. examples/run_bar_pomcp.jl --config config/bar_pomcp.toml

julia --project=. examples/run_bar_pomdp_episode.jl --config config/bar_pomcp_episode.toml

################## R-BA-POMCP
julia --project=. examples/run_r_ba_pomcp.jl --config config/r_ba_pomcp.toml

julia --project=. examples/run_r_ba_pomdp_episode.jl --config config/r_ba_pomcp_episode.toml

################## CAR-MCTS
julia --project=. examples/run_car_mcts.jl --config config/car_mcts.toml

julia --project=. examples/run_car_mcts_episode.jl --config config/car_mcts_episode.toml

################## LUI
julia --project=. examples/run_lui_pomdp.jl --config config/lui_pomdp.toml

julia --project=. examples/run_lui_pomdp_episode.jl --config config/lui_pomdp_episode.toml

