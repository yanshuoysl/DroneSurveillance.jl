module POSysadminRBAExperiment

using Random: MersenneTwister, rand
using TOML
import POMDPs

include(joinpath(@__DIR__, "..", "..", "..", "src", "BARPOMCP.jl"))
using .DroneSurveillanceAdaptive: episode_json
using .BARPOMCP: @measure_component
include(joinpath(@__DIR__, "..", "src", "POSysadmin.jl"))
include(joinpath(@__DIR__, "..", "src", "r_ba_pomcp.jl"))
using .POSysadmin
using .POSysadminRBAPOMCP
using .POSysadminRBAPOMCP: PRIOR_ROW_COUNTS, DEFAULT_PARTICLES

const POLICY = SysAdminRBAPolicy
const PLANNER_SLUG = "r_ba_pomcp"
const DEFAULT_CONFIG = joinpath(@__DIR__, "..", "config", "$PLANNER_SLUG.toml")

function extra_planning_options(settings, _)
    filtering = get(settings, "filtering", Dict())
    filtering isa AbstractDict || throw(ArgumentError("[filtering] must be a TOML table"))
    particles = get(filtering, "particles", DEFAULT_PARTICLES)
    particles isa Int && particles > 0 || throw(ArgumentError("particles must be a positive integer"))
    return (; particles)
end

planner_metadata(policy) = (; planner="R-BA-POMCP", prior="nominal", prior_row_counts=PRIOR_ROW_COUNTS,
                            filtering="rejection_sampling", policy.particles)
trial_action_value(branch) = branch.visits == 0 ? nothing : branch.q

function trial_search(policy, belief; limit, profile)
    return @measure_component profile :search search(policy, belief; limit)
end

function trial_update(updater, belief, a, o, profile)
    return @measure_component profile :resampling POMDPs.update(updater, belief, a, o)
end

include("experiment.jl")

run_r_ba_pomcp_experiment(path=DEFAULT_CONFIG; io=stdout) = run_experiment(path; io)

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    POSysadminRBAExperiment.main(ARGS)
end
