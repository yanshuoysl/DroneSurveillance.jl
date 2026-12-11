cd /home/ysl/DroneSurveillance.jl

################## BAR-POMDP


################## BAR-POMCP
julia --project=. benchmarks/collision_avoidance/test/run_bar_pomcp.jl \
      --config benchmarks/collision_avoidance/config/bar_pomcp.toml

################## R-BA-POMCP
julia --project=. benchmarks/collision_avoidance/test/run_r_ba_pomcp.jl \
      --config benchmarks/collision_avoidance/config/r_ba_pomcp.toml

################## CAR-MCTS
julia --project=. benchmarks/collision_avoidance/test/run_car_mcts.jl \
      --config benchmarks/collision_avoidance/config/car_mcts.toml

################## LUI
julia --project=. benchmarks/collision_avoidance/test/run_lui_pomdp.jl \
      --config benchmarks/collision_avoidance/config/lui_pomdp.toml
