# R-BA-POMCP benchmark

Pass the configuration path explicitly when running from the repository root.

```bash
julia --project=. examples/run_r_ba_pomcp.jl --config config/r_ba_pomcp.toml
```

The supplied configuration uses the same map, simulation seed, horizon, fault budget, lookahead, and particle count as the BAR-POMCP example. Each run creates a new output directory with `episode.jsonl`, `rewards.csv`, `rewards.svg`, `timing.json`, and `console.log`. Each decision records the root value estimate and visit count for every action in `episode.jsonl` and `console.log`. Episodes that execute an action also save `drone_steps.gif` and per-step JPGs with action-value charts under `steps/` by default. The `[output]` table controls GIF and JPG generation.

The single-episode and batch configs both default to `simulation_budget_mode = "simulations"`, which uses `simulations` per decision. Set `simulation_budget_mode = "time_budget"` to run simulations for `simulation_time_budget_seconds` per decision. The timer covers the MCTS simulation loop. An in-progress trajectory finishes before the deadline check. Each decision logs `simulations_completed` and `simulation_elapsed_seconds`.

The Julia implementation follows the upstream `RBAPOUCT` search, including fresh action-observation trees, UCB selection, random tie breaks and rollouts, sample-average backups, and greedy action selection. In upstream `KeepCounts` mode, regular Dirichlet sampling redraws the probabilities on each step. This benchmark follows Algorithm 4 for model sampling. It draws each Dirichlet row on first use and reuses that draw through the end of the same tree traversal and rollout. [Upstream source at d6ea519](https://github.com/sammiekatt/fba-pomdp/blob/d6ea519efae61f9722a2b37ac9bbe5bb835cb4e4/src/planners/bayes-adaptive/RBAPOUCT.cpp) · [Katt, Oliehoek, and Amato, 2017](https://proceedings.mlr.press/v70/katt17a.html)

The drone adaptation uses a Bayesian transition row over feasible successor configuration and fault-mode pairs for each source configuration, mode, and action. It starts with the simulator's all-two prior and uses the known camera model, so the simulated joint dynamics are the product of the sampled transition row and the camera likelihood. The equally weighted particle belief tracks configuration, fault mode, and transition counts. After each real nonterminal observation, rejection sampling retains compatible proposals and increments the sampled transition count once per accepted particle. The physical fault schedule and ground-truth mode stay inside the simulator. Collision earns −1, ordinary steps earn 0, and goal entry earns +1.

If a finite particle belief loses every state that can produce an observed camera reading, the filter reports zero support and stops the run.

Run the focused regression tests with `julia --project=. test/test_r_ba_pomcp.jl`.
