"""
    adaptive_reward(pomdp, s::AdaptiveState, action, sp::AdaptiveState)
    reward(pomdp, s::AdaptiveState, action, sp::AdaptiveState)

An active source earns +1 on goal entry, -1 on obstacle or boundary collision,
and 0 on other transitions. Absorbing transitions earn 0.
"""
function adaptive_reward(pomdp::DroneSurveillancePOMDP, s::AdaptiveState,
                          action::Integer, sp::AdaptiveState)
    source = transition_source(pomdp, s, action)
    destination = adaptive_state(pomdp, sp.config, sp.mode)
    sp.config == destination.config && sp.outcome == destination.outcome ||
        throw(ArgumentError("destination configuration or outcome is inconsistent with the map"))
    is_feasible_successor(pomdp, s.config, s.mode, action, sp.config, sp.mode) ||
        throw(ArgumentError("reward requires a feasible configuration/mode transition"))
    is_terminal(source) && return 0.0
    is_unsafe(destination) && return -1.0
    return is_goal(destination) ? 1.0 : 0.0
end

POMDPs.reward(pomdp::DroneSurveillancePOMDP, s::AdaptiveState,
              action::Integer, sp::AdaptiveState) = adaptive_reward(pomdp, s, action, sp)
