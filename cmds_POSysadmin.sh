cd /home/ysl/DroneSurveillance.jl

################## BAR-POMDP


################## BAR-POMCP
julia --project=. benchmarks/POSysadmin/test/run_bar_pomcp.jl \
      --config benchmarks/POSysadmin/config/bar_pomcp.toml

################## R-BA-POMCP
julia --project=. benchmarks/POSysadmin/test/run_r_ba_pomcp.jl \
      --config benchmarks/POSysadmin/config/r_ba_pomcp.toml

################## CAR-MCTS

################## LUI
julia --project=. benchmarks/POSysadmin/test/run_lui_pomdp.jl \
      --config benchmarks/POSysadmin/config/lui_pomdp.toml
