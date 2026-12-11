module POSysadminBARExperiment

using Random: MersenneTwister, rand
using TOML
import POMDPs

include(joinpath(@__DIR__, "..", "..", "..", "src", "BARPOMCP.jl"))
using .DroneSurveillanceAdaptive: episode_json
using .BARPOMCP: @measure_component
include(joinpath(@__DIR__, "..", "src", "POSysadmin.jl"))
include(joinpath(@__DIR__, "..", "src", "bar_pomcp.jl"))
using .POSysadmin
using .POSysadminBARPOMCP

const POLICY = SysAdminBARPolicy
const PLANNER_SLUG = "bar_pomcp"
const DEFAULT_CONFIG = joinpath(@__DIR__, "..", "config", "$PLANNER_SLUG.toml")

extra_planning_options(_, plan) = (; epsilon=get(plan, "epsilon", 0.05))
planner_metadata(policy) = (; policy.epsilon, prior=isempty(policy.training_counts) ? :uniform : :warmup)
trial_search(policy, belief; limit, profile) = plan_action!(policy, belief; limit, profile)
trial_action_value(branch) = branch.q

function trial_update(updater, belief, a, o, profile)
    return @measure_component profile :exact_posterior POMDPs.update(updater, belief, a, o)
end

include("experiment.jl")
include("bar_warmup_io.jl")

run_bar_pomcp_experiment(path=DEFAULT_CONFIG; io=stdout) = run_experiment(path; io)

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    POSysadminBARExperiment.main(ARGS)
end
