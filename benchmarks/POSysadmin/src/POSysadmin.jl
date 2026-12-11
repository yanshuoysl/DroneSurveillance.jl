module POSysadmin

using Random: AbstractRNG, rand
using POMDPTools: Deterministic, SparseCat
import POMDPs

export SysAdminPOMDP, DEFAULT_HORIZON

# Reference: benchmarks/fba-pomdp at d6ea519, src/domains/sysadmin/SysAdmin.cpp.
# The C++ code computes the complements in Float32 before promoting for pow.
const BASE_SURVIVAL = Float64(1f0 - 0.025f0)
const NEIGHBOR_SURVIVAL = Float64(1f0 - 0.075f0)
const REBOOT_SUCCESS = Float64(0.95f0)
const OBSERVATION_ACCURACY = Float64(0.95f0)
const REBOOT_COST = 1.0

# The fork stops episodes externally in Episode.cpp using the Conf.hpp defaults.
const DEFAULT_HORIZON = 10
const DEFAULT_DISCOUNT = 0.95

"""
    SysAdminPOMDP(n, topology; discount=0.95)

The SysAdmin simulator from the `fba-pomdp` fork. Use `:independent` for
machines with no neighbors or `:linear` for a line of `n` machines.

States are bit masks, with bit `i` set when machine `i` is working. For the
zero-based machine `i`, action `i` pings it and action `n + i` reboots it.
After either action, observation `0` reports failed and `1` reports working.
The POMDPs.jl index functions convert these identifiers to one-based indices.

All machines start working. The underlying process is continuing. For the
fork's default experiment length, run with `HistoryRecorder(max_steps=DEFAULT_HORIZON)`.
"""
struct SysAdminPOMDP <: POMDPs.POMDP{Int,Int,Int}
    n::Int
    topology::Symbol
    discount::Float64

    function SysAdminPOMDP(n::Integer, topology::Symbol; discount::Real=DEFAULT_DISCOUNT)
        # The reference stores the number of states in a signed C++ int.
        1 <= n <= 30 || throw(ArgumentError("the number of machines must be in 1:30"))
        topology in (:independent, :linear) ||
            throw(ArgumentError("topology must be :independent or :linear"))
        γ = Float64(discount)
        0 < γ <= 1 || throw(ArgumentError("discount must be in (0, 1]"))
        return new(Int(n), topology, γ)
    end
end

POMDPs.states(model::SysAdminPOMDP) = 0:((1 << model.n) - 1)
POMDPs.actions(model::SysAdminPOMDP) = 0:(2 * model.n - 1)
POMDPs.observations(::SysAdminPOMDP) = 0:1
POMDPs.initialstate(model::SysAdminPOMDP) = Deterministic(last(POMDPs.states(model)))
POMDPs.discount(model::SysAdminPOMDP) = model.discount
POMDPs.isterminal(::SysAdminPOMDP, ::Int) = false

function checked_index(values, value)
    value in values || throw(BoundsError(values, value + 1))
    return value + 1
end

POMDPs.stateindex(model::SysAdminPOMDP, s::Int) = checked_index(POMDPs.states(model), s)
POMDPs.actionindex(model::SysAdminPOMDP, a::Int) = checked_index(POMDPs.actions(model), a)
POMDPs.obsindex(model::SysAdminPOMDP, o::Int) = checked_index(POMDPs.observations(model), o)

working(s, computer) = !iszero(s & (1 << computer))
reboot_target(model, a) = a >= model.n ? a - model.n : -1

function failing_neighbors(model, s, computer)
    model.topology === :independent && return 0
    left_failed = computer > 0 && !working(s, computer - 1)
    right_failed = computer < model.n - 1 && !working(s, computer + 1)
    return Int(left_failed) + Int(right_failed)
end

keeps_running(model, s, computer) =
    BASE_SURVIVAL * NEIGHBOR_SURVIVAL^failing_neighbors(model, s, computer)

function next_working_probability(model, s, computer, rebooted)
    survives = working(s, computer) ? keeps_running(model, s, computer) : 0.0
    return computer == rebooted ? survives + (1 - survives) * REBOOT_SUCCESS : survives
end

function POMDPs.transition(model::SysAdminPOMDP, s::Int, a::Int)
    POMDPs.stateindex(model, s)
    POMDPs.actionindex(model, a)
    rebooted = reboot_target(model, a)
    successors = [0]
    probabilities = [1.0]

    # Each bit depends on the pre-action mask and its own random draws.
    # Extend the current successor masks with the next working bit in order.
    for computer in 0:(model.n - 1)
        working(s, computer) || computer == rebooted || continue
        p_working = next_working_probability(model, s, computer, rebooted)
        for i in eachindex(successors)
            mass = probabilities[i]
            push!(successors, successors[i] | (1 << computer))
            push!(probabilities, mass * p_working)
            probabilities[i] = mass * (1 - p_working)
        end
    end
    return SparseCat(successors, probabilities)
end

function POMDPs.observation(model::SysAdminPOMDP, a::Int, sp::Int)
    POMDPs.actionindex(model, a)
    POMDPs.stateindex(model, sp)
    p_working = working(sp, a % model.n) ? OBSERVATION_ACCURACY : 1 - OBSERVATION_ACCURACY
    return SparseCat(POMDPs.observations(model), (1 - p_working, p_working))
end

function POMDPs.reward(model::SysAdminPOMDP, s::Int, a::Int, sp::Int)
    POMDPs.stateindex(model, s)
    POMDPs.actionindex(model, a)
    POMDPs.stateindex(model, sp)
    return count_ones(sp) - REBOOT_COST * (a >= model.n)
end

function POMDPs.reward(model::SysAdminPOMDP, s::Int, a::Int)
    POMDPs.stateindex(model, s)
    POMDPs.actionindex(model, a)
    rebooted = reboot_target(model, a)
    expected_working = sum(next_working_probability(model, s, computer, rebooted)
                           for computer in 0:(model.n - 1))
    return expected_working - REBOOT_COST * (a >= model.n)
end

function POMDPs.gen(model::SysAdminPOMDP, s::Int, a::Int, rng::AbstractRNG)
    POMDPs.stateindex(model, s)
    POMDPs.actionindex(model, a)
    rebooted = reboot_target(model, a)
    sp = s

    # Draw for every machine, using the old mask for all neighbor checks.
    for computer in 0:(model.n - 1)
        if rand(rng) > keeps_running(model, s, computer)
            sp &= ~(1 << computer)
        end
    end
    if rebooted >= 0 && rand(rng) < REBOOT_SUCCESS
        sp |= 1 << rebooted
    end

    correct = rand(rng) < OBSERVATION_ACCURACY
    o = Int(correct == working(sp, a % model.n))
    r = POMDPs.reward(model, s, a, sp)
    return (; sp, o, r)
end

end # module
