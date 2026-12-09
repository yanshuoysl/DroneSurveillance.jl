# LUI-POMDP benchmark

```sh
julia --project=. examples/run_lui_pomdp.jl --config config/lui_pomdp.toml
julia --project=. test/test_lui_pomdp.jl
```

Each trial builds an interval model, collects the configured number of optimistic
training trajectories, and evaluates its final pessimistic policy on a separate
simulator trajectory. The pessimistic policy is also evaluated at the initial
prior and after each learning batch, using the same evaluation seed within a
trial. Training trajectories and their exploration randomization have their own
seed streams. Under the default configuration, the map, evaluation seed
sequence, and random fault-schedule distribution match the BAR-POMCP episode
benchmark. Set `[experiment].episodes = 100` for a 100-trial batch. For paired
fixed-schedule trials, enter the same fault steps and actions in both configs.

## Reference procedure

The benchmark implements Suilen, Simão, Parker and Jansen's Linearly Updating
Intervals from *Robust Anytime Learning of Markov Decision Processes* (NeurIPS
2022). It uses the paper's Definition 3, capped prior strengths from §5.4,
optimistic exploration with weight ξ on the greedy action and the remaining
weight uniformly distributed over the other five commands, and the
state-action doubling rule in supplement Algorithm 1. Counts are accumulated
between complete trajectories. The last batch is processed even if a counter
has yet to double. The robust policy maximizes the pessimistic finite-horizon
expected reward. The optimistic policy maximizes the optimistic counterpart.
Both use interval Bellman backups over admissible probability rows, allocating
probability mass in successor value order. Trajectories end at the goal,
collision, or simulator horizon. The drone reward objective uses
`[simulation].episode_horizon` as its horizon. Each decision uses the full
remaining number of commands.

The default `semantics = "paper"` uses empirical frequencies across all
successors for the two prior-data conflict tests, caps each strength endpoint
separately, and computes the next exploration policy after the model update.
For comparison with the released code, `semantics = "reference"` reproduces
the integer division and observed-successor conflict tests in
`BayesianEstimator.java`, the shared lower strength cap, and the one-update lag
of the exploration policy in `LearnVerify.java`. An infeasible interval
produced by the release arithmetic raises an error. Both modes use the drone
simulator's configured maximum length in actions.

Sources include the [paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b931c44c35ce09e942edab7003eb3daa-Abstract-Conference.html),
[Supplement Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/b931c44c35ce09e942edab7003eb3daa-Supplemental-Conference.pdf),
and [LUIaard revision 0db7f50](https://github.com/LAVA-LAB/luiaard/tree/0db7f50bcfafd6da24359bd7cb829ffa73e6c97d).
The Julia implementation is independent of PRISM.

## Partial observability and faults

The hyperstate is the robot pose (position and heading), the six persistent
fault flags, and the sparse Dirichlet count vector with the simulator's prior
of two. The transition graph is the union of physically feasible transitions
over possible fault schedules. A healthy command executes, a frozen command
stays, and at most one new fault can activate before a command. Deterministic
rows are fixed at probability one. The learned interval model pools data across
trajectories and omits the unknown time and action of each scheduled fault.

Filtering uses the existing camera observation likelihood and a nominal row
inside each learned interval simplex. Within an epoch these rows are fixed.
The exact forward filter retains the pose/mode marginal and keeps its forward
messages as an implicit posterior over the full hyperstate. Each path increments
its own joint transition count once. At the end of a training trajectory,
backward sampling draws one complete latent path from that posterior. Its
integer count increments supply the LUI update. This keeps the paper's
integer-count estimator and avoids using the simulator's true poses, modes,
or Dirichlet counts as training labels.

Action selection averages optimistic or pessimistic interval-MDP action values
under the current camera belief and chooses a common action. Future backups
assume the latent physical state is available. This is the belief-weighted
approximation used to adapt the reference MDP policies. The
`mdp_robust_value` and `mdp_optimistic_value` columns describe the fully observed
planning model. The `total_reward` on the separate simulator run measures the
camera-based policy. The reward is +1 on goal entry, -1 on obstacle or
boundary collision, and 0 otherwise.

## Output

Each batch writes `episodes.csv`, `summary.csv`, and a copy of its TOML config.
Each trial writes `learning_curve.csv`, `training_trajectories.csv`, and
`learned_intervals.json`. The final pessimistic evaluation uses the shared
episode artifacts. These include `episode.jsonl`, `rewards.csv`,
`rewards.svg`, `timing.json`, `console.log`, `drone_steps.gif`, and the JPEG
frames under `steps/`. Training step counts and epoch policy computation times
are recorded separately from final evaluation timing.
