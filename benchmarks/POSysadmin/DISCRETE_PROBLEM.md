# Discrete partially observable SysAdmin

An administrator maintains a network of computers by pinging or rebooting one computer at a time. The Julia model follows the `fba-pomdp` fork at commit `d6ea519`. Machine breakdowns and reboot outcomes follow the same probabilities at every step for a given state and action. [C++ simulator](../fba-pomdp/src/domains/sysadmin/SysAdmin.cpp) · [Julia simulator](src/POSysadmin.jl)

## State and initial distribution

The hidden state is $s=(s_0,\ldots,s_{n-1})\in\{0,1\}^n$. A bit $s_i=1$ means computer $i$ is working, and $s_i=0$ means it has failed. The integer state identifier is $\sum_{i=0}^{n-1}2^i s_i$. The initial distribution puts all its mass on $s=(1,\ldots,1)$, with identifier $2^n-1$.

Network size and topology are known to the agent. Select the topology when constructing the model.

| Julia topology | `fba-pomdp` domain | Neighbors of computer $i$ |
| --- | --- | --- |
| `:independent` | `independent-sysadmin` | None |
| `:linear` | `linear-sysadmin` | $i-1$ and $i+1$ where present, with one neighbor at each end of a line of two or more computers |

## Actions

There are $2n$ actions. All actions are available in every state, including rebooting a working computer.

| Identifier | Action | Effect |
| --- | --- | --- |
| $i$ | Ping computer $i$ | Report its status after this step's breakdowns |
| $n+i$ | Reboot computer $i$ | Attempt to restore it after this step's breakdowns, then report its status |

For three computers, identifiers `0`–`2` ping and `3`–`5` reboot. The state, action, and observation identifiers follow the fork's zero-based convention. `stateindex`, `actionindex`, and `obsindex` return one-based indices for Julia arrays.

## Transitions

Let $d_i(s)$ count the failed neighbors of computer $i$ in the state at the start of the step. A working computer survives the breakdown portion of the step with probability $0.975\,(0.925)^{d_i(s)}$. A failed computer stays failed during this portion. The simulator draws independently for each computer using the same pre-action state, so a new breakdown can affect its neighbors' breakdown probabilities starting on the following step.

Let $q_i(s)$ be the probability computer $i$ is working after breakdowns and before any reboot.

$$
q_i(s)=s_i\,0.975\,(0.925)^{d_i(s)}.
$$

A reboot independently succeeds with probability $0.95$ and sets its target to working. A failed reboot leaves that computer in the state produced by the breakdown draw. The probability that computer $i$ is working in $s'$ is therefore

$$
p_i(s,a)=
\begin{cases}
q_i(s)+(1-q_i(s))\,0.95, & a=n+i,\\
q_i(s), & \text{otherwise}.
\end{cases}
$$

The transition probability $T(s'\mid s,a)$ is the product of the per-computer probabilities. Use $p_i(s,a)$ where $s'_i=1$ and $1-p_i(s,a)$ where $s'_i=0$. For example, from $(0,1,0)$ in the three-computer linear network, the middle computer stays working after a ping with probability $0.975\,(0.925)^2$. Rebooting that computer adds the chance that a successful reboot restores it after a breakdown.

The formulas show the parameter values as decimals. The implementation uses the same single-precision constants and complement calculations as the C++ simulator.

## Observations

Both ping and reboot return a binary reading of the target computer's **post-transition** status. Observation $0$ reports failed and observation $1$ reports working. For the target $i=a\bmod n$,

$$
O(o\mid a,s')=
\begin{cases}
0.95, & o=s'_i,\\
0.05, & o\neq s'_i.
\end{cases}
$$

The sensor error is independent of the breakdown and reboot draws. The fork's episode loop passes the action and this reading to the belief updater and uses the reward to score the return. [C++ episode loop](../fba-pomdp/src/experiments/Episode.cpp)

## Reward and termination

Each working computer in the **post-transition** state contributes $+1$. A reboot costs $1$ regardless of its outcome. A ping has zero action cost.

$$
r(s,a,s')=\sum_{i=0}^{n-1}s'_i-\mathbf{1}\{a\geq n\}.
$$

The objective is to maximize the expected discounted sum of rewards. The POMDP is continuing, even when every computer has failed. The experiment runner stops at the episode horizon. The fork's defaults are $H=10$ decisions and $\gamma=0.95$, with the first step's reward undiscounted. [Fork experiment defaults](../fba-pomdp/src/configurations/Conf.hpp)

## Run the Julia simulator

From the DroneSurveillance repository root, instantiate the benchmark project and start Julia with it active.

```sh
julia --project=benchmarks/POSysadmin -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmarks/POSysadmin
```

Run one seeded episode under a random policy.

```julia
using POSysadmin, POMDPs, POMDPTools, Random

model = SysAdminPOMDP(3, :linear)
policy = RandomPolicy(model; rng=MersenneTwister(2))
simulator = HistoryRecorder(; rng=MersenneTwister(1), max_steps=DEFAULT_HORIZON)
history = simulate(simulator, model, policy)
discounted_reward(history)
```

Use `SysAdminPOMDP(3, :independent)` for the three-computer independent network. The Julia and C++ implementations use different random number generators. Replaying the same uniform draws yields the same step outcomes.

Run the benchmark checks from the repository root.

```sh
julia --project=benchmarks/POSysadmin -e 'using Pkg; Pkg.test()'
```

## Run BAR-POMCP with Beta-CDF uncertainty

Use the repository root environment, which provides the dependencies of the
shared BAR-POMCP code.

```sh
julia --project=. benchmarks/POSysadmin/test/run_bar_pomcp.jl
julia --project=. benchmarks/POSysadmin/test/test_bar_pomcp.jl
```

The planner starts with two Dirichlet pseudo-counts per feasible successor of
each state-action pair. It reuses the DroneSurveillance Beta-CDF bounds and
minimizes expected discounted return over the bounded transition row for each
backup. The nominal simulator generates the real transitions. The updater
conditions on the binary reading using the selected action's worst-case rows
and tracks the transition counts of each hidden-state hypothesis.

Edit [the default config](config/bar_pomcp.toml) or pass `--config PATH` to set
the machine count, topology, episode length, lookahead, seeds, simulation budget,
and per-row `epsilon`. Fixed-count budgets are reproducible for fixed seeds.
Time budgets apply to tree simulations after search setup and are checked
after each completed simulation. The default run uses three machines in a line
and ten decisions. Exact filtering enumerates state and count hypotheses, so
larger networks or longer runs can require substantially more time and memory.

Each batch saves its config, episode and summary CSVs, and per-trial JSONL
events and timing under `test/output/bar_pomcp/` by default. In `episodes.csv`,
`planning_seconds_per_step` is the mean planning time per decision for that
episode. In `summary.csv`, `mean_planning_seconds_per_step` is total planning
time divided by the number of decisions across all trials. Each step event in
`episode.jsonl` records the individual decision time as `planning_seconds`.

The step log records the immediate `reward`, the running sum as
`cumulative_reward`, and the running discounted sum as `discounted_reward`.
The final sums appear in `episodes.csv` as `total_reward` and
`discounted_reward`. The corresponding columns in `summary.csv` average
those final sums across trials.

### Compare BAR-POMCP and LUI with shared warm-up data

First run LUI with `[learning].trajectories = 20` and
`[experiment].steps = 20`. The batch writes each trial's training actions and
observations to `warmup.csv`. Use the resulting LUI batch directory in the
BAR-POMCP config.

```toml
[learning]
trajectories = 20
data_directory = "../test/output/lui_pomdp/lui_pomdp_batch_..."
```

`data_directory` is relative to the BAR config unless it is an absolute path.
BAR matches each replay by evaluation seed and starts each warm-up trajectory
with the benchmark's initial machine distribution. It estimates latent
transition counts by smoothing the observations under the current row means.
It adds these expected counts to the two pseudo-counts per feasible successor
before building the existing Beta-CDF regions. Evaluation resets the physical
belief and retains the learned count table. The run still updates its
transition counts online.

Set `trajectories = 0` for the original BAR baseline. To compare the three
conditions, use the same evaluation seeds for LUI, BAR with zero warm-up, and
BAR with the LUI replay. The BAR CSV and timing JSON report the replay fit time
separately from evaluation planning. LUI reports its training cost, including
collecting the trajectories that BAR replays.

## Run R-BA-POMCP

```sh
julia --project=. benchmarks/POSysadmin/test/run_r_ba_pomcp.jl
julia --project=. benchmarks/POSysadmin/test/test_r_ba_pomcp.jl
```

The planner follows upstream [RBAPOUCT](../fba-pomdp/src/planners/bayes-adaptive/RBAPOUCT.cpp)
for UCT selection, random rollouts, and sample-average backups. Following
[Algorithm 4](https://proceedings.mlr.press/v70/katt17a/katt17a.pdf#page=4), it
draws one posterior model per simulated trajectory. It samples a transition or
observation row the first time it needs that row and reuses the draw through
tree traversal and rollout.

The tabular prior follows the upstream [SysAdmin prior](../fba-pomdp/src/domains/sysadmin/SysAdminFlatPrior.cpp)
with 10,000 pseudo-counts per transition and observation row, distributed in
proportion to the Julia simulator probabilities. In the linear topology those
probabilities use the reboot target's actual neighbors. Each trial initializes
100 particles with all machines working. After a real action, the filter
proposes successors and observations from the particles' posterior predictive
distributions. It keeps the proposals that match the real observation and
increments both the transition and observation counts for each accepted child.

[The default config](config/r_ba_pomcp.toml) pairs the model, seeds, 20-step
episodes, 10-step lookahead, and 0.5-second tree budget with the BAR-POMCP
config. Set `filtering.particles` to change the particle count, or set
`planning.simulation_budget_mode = "simulations"` for reproducible fixed-count
runs. Batches under `test/output/r_ba_pomcp/` use the same reward and timing
fields as BAR-POMCP. The start event records the prior and particle count.
The planners use different priors, which also affect the paired scores.

## Run LUI-POMDP

```sh
julia --project=. benchmarks/POSysadmin/test/run_lui_pomdp.jl \
  --config benchmarks/POSysadmin/config/lui_pomdp.toml
julia --project=. benchmarks/POSysadmin/test/test_lui_pomdp.jl
```

Each trial trains a fresh interval model with optimistic exploration, then scores
its frozen pessimistic policy on the same evaluation seed as the other planners.
The default config uses three machines in a line, 20 decisions per episode, a
10-step lookahead, and 20 training episodes per trial. Set
`[learning].trajectories = 0` to evaluate the prior. Training simulation,
exploration, and latent-path sampling use RNG streams separate from evaluation.

The planner starts with wide intervals over mechanically feasible successors.
The nominal rows used for exact filtering start uniform and change when the
intervals change. During each training episode, the learner uses only the issued
actions and noisy binary readings. At the end it samples one complete latent
state path backward through the filtered beliefs, including the final transition.
Counts from uncertain rows are committed on state-action count doubling and after
the last training episode. `[learning].semantics = "paper"` uses the shared LUI
paper update. `"reference"` uses the existing compatibility update and the
one-epoch lag in the optimistic exploration policy.

The interval Bellman backups optimize the post-transition reward and discounted
continuation together. Decisions maximize the belief-weighted action values at
the smaller of the lookahead and the remaining episode length. Future backups
assume the state is observed (QMDP). Filtering and the value tables enumerate
machine-state masks, so the tabular adapter is intended for small networks.

Batches default to `test/output/lui_pomdp/` and save the same return and
per-decision timing metrics as the other POSysadmin runners. The evaluation
`episode.jsonl` records each action value. Each trial also saves
`learning_curve.csv`, `training_trajectories.csv`, and `learned_intervals.json`.
The learning curve evaluates the prior and each committed epoch using the trial's
evaluation seed and reports the fully observed interval-MDP values alongside
partially observed returns. `episodes.csv` reports training decisions, and
`timing.json` records training, policy solves, and checkpoint evaluations
separately from the final policy's decision timing.
