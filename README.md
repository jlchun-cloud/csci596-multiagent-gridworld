# Parallel Multi-Agent GridWorld Search with MPI

CSCI 596 Scientific Computing & Visualization final project.

## Overview

This project studies cooperative search in a 2D GridWorld using multiple agents and MPI-based information sharing. Each agent searches for a hidden goal, remembers which cells it has checked, and can periodically share newly discovered cells with the rest of the team.

The project asks two linked questions:

1. **Behavioral:** How does information-sharing frequency affect search efficiency and redundant exploration?
2. **Parallel systems:** How does the distributed simulator scale as the number of MPI ranks increases, and how much time is spent communicating?

The core implementation uses a deterministic scripted search policy rather than reinforcement learning so that communication and scaling effects can be measured cleanly.

## Exploration Visualization

The figure below compares the same 64×64 GridWorld with 8 agents over 200 simulation rounds.

- Left: no information sharing between agents
- Right: agents share newly explored cells every round (`K=1`)

![Exploration comparison](figures/exploration_no_sharing_vs_k1.png)

For this illustrative seed, the no-sharing condition did not reach the goal within 200 rounds and had 21.7% redundant exploration. With `K=1`, the team reached the goal at round 124 and redundancy decreased to 8.5%.

This visualization illustrates how shared exploration information can reduce repeated coverage. Aggregate conclusions are based on the multi-seed experiments rather than this single example.

## System


Each agent stores local visited-cell information. A new observation has the form:

```text
(x, y, timestep, result)
```

where `result` indicates whether the hidden goal was found at that cell.

Agents share only **new observations since the previous synchronization** (delta sharing), not their entire exploration history.

```text
local exploration
      ↓
new observations
      ↓
MPI Allgatherv every K rounds
      ↓
shared explored-cell knowledge
      ↓
future search decisions
```

We compare:

- no sharing
- `K = 20`
- `K = 5`
- `K = 1` (share every round)

## Deterministic Parallel Semantics

To make results independent of rank count and execution order:

- simulation time advances once per round;
- all agents choose actions from the start-of-round state before any moves are applied;
- each agent has an independent RNG stream based on `(seed, agent_id)`;
- the goal uses a separate RNG stream;
- policy ties are broken randomly but reproducibly using `(seed, agent_id, round)`.

These changes allow the same simulated problem to be distributed across different numbers of MPI ranks without changing the behavior.

The policy moves each agent toward a nearest unexplored cell. Two implementations make identical moves: the default full-grid scan (`agents/scripted_policy.py`) and an expanding search (`agents/ring_policy.py`, `--policy ring`) that checks cells at distance 1, 2, 3, … and stops at the first unexplored one, so its cost does not grow with grid size.

## MPI Regression Validation

A fixed 8×8 regression test with 4 agents was run using `P = 1, 2, 4, 8` MPI ranks. For every communication setting, the behavioral result was identical across rank counts.

| Sharing | Goal round | Winner | Duplicate exploration | Sync events | Updates sent |
| --- | ---: | ---: | ---: | ---: | ---: |
| No sharing | 5 | 1 | 2 | 0 | 0 |
| `K = 20` | 5 | 1 | 2 | 1 | 4 |
| `K = 5` | 5 | 1 | 2 | 1 | 4 |
| `K = 1` | 5 | 1 | 0 | 5 | 20 |

This test is used as a **correctness/regression test**, not as the main scientific result.

## Preliminary Behavioral Results

We next ran a 10-seed pilot using:

- 64×64 grid
- 8 agents
- random seeded starts and hidden goals
- `K ∈ {None, 20, 5, 1}`

| Sharing | Mean goal round | Mean redundancy | Mean duplicate exploration |
| --- | ---: | ---: | ---: |
| No sharing | 492.3 | 27.8% | 1605.7 |
| `K = 20` | 334.8 | 8.4% | 321.0 |
| `K = 5` | 307.4 | 6.5% | 230.8 |
| `K = 1` | 275.5 | 4.2% | 134.5 |

The strongest preliminary pattern is that more frequent sharing substantially reduces redundant exploration. Goal-finding time improves on average but is more variable: in some seeds, sharing changes the search pattern in a way that reaches the particular goal later.

### Exploration behavior

The figure above compares the same 64×64 GridWorld with 8 agents over 200 simulation rounds under two conditions: no sharing and sharing every round (`K=1`). For this illustrative seed, the no-sharing condition did not reach the goal within the 200-round window and had 21.7% redundant exploration. With `K=1`, the team reached the goal at round 124 and redundancy decreased to 8.5%. This visualization gives an intuitive example of how shared information helps agents avoid re-exploring cells that teammates have already checked.

### Goal-finding variability across seeds

![Per-seed goal-finding variability](figures/goal_round_per_seed_10seeds.png)

Each line represents one random seed evaluated under all four sharing conditions. Lower goal rounds indicate faster goal discovery. The plot shows that communication often improves performance, but there is still substantial variability across environments. Some seeds benefit dramatically from more frequent sharing, while a few show smaller improvements or non-monotonic changes because the exploration trajectories differ.

### Mean goal-finding time

![Goal round vs sharing](figures/goal_round_vs_sharing_10seeds.png)

This bar chart summarizes the average goal-finding time across the 10-seed pilot. Mean goal round decreases from 492.3 with no sharing to 334.8 for `K=20`, 307.4 for `K=5`, and 275.5 for `K=1`. On average, more frequent sharing helps the team locate the hidden goal faster.

### Redundant exploration

![Redundancy vs sharing](figures/redundancy_vs_sharing_10seeds.png)

This figure shows the mean redundancy rate across the same 10 seeds. Redundancy falls sharply from 27.8% with no sharing to 8.4% for `K=20`, 6.5% for `K=5`, and 4.2% for `K=1`. This is the clearest behavioral result: communication substantially reduces duplicate work across agents.

> **Note:** These are preliminary 10-seed pilot results. The final analysis will use more seeds and will separately evaluate MPI runtime and synchronization cost.


## Repository Structure

```text
agents/         agent state, memory, and scripted policy
env/            GridWorld environment
mpi_search/     rank decomposition, MPI communication, distributed driver
run_scripts/    Slurm experiment scripts
analysis/       parsing and plotting utilities
tests/          serial and regression tests
results/        summarized experimental data
figures/        generated plots
docs/           project planning / supporting documentation
REPORT.md       paper-style technical report
```

## Running on USC Discovery

```bash
cd /project2/anakano_429/jlchun/csci596-multiagent-grid
source env.sh
```

Run the serial sharing regression:

```bash
PYTHONPATH=. python tests/test_sharing.py
```

Submit the MPI fixed-layout regression:

```bash
sbatch run_scripts/regression_fixed.sl
```

Submit the randomized serial-vs-MPI regression (1/2/3/5/8 ranks):

```bash
sbatch run_scripts/regression_random.sl
```

Submit the 10-seed behavioral pilot:

```bash
sbatch run_scripts/many_seeds_pilot.sh
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for environment details and the full list of experiment scripts.

## Metrics

Behavioral metrics:

- rounds to goal
- unique cells explored
- duplicate exploration
- redundancy fraction
- synchronization events
- logical observation updates shared

Parallel-performance metrics (final experiments):

- total runtime
- synchronization time
- speedup
- parallel efficiency
- communication fraction

`updates_sent` is a logical observation count; it is not the same as actual MPI bytes or communication time.

## Current Status

- [x] Custom deterministic GridWorld
- [x] Scripted multi-agent search policy
- [x] Per-agent local memory
- [x] Delta information sharing
- [x] Serial no-sharing/sharing baselines
- [x] Rank-invariant MPI implementation
- [x] Fixed-layout MPI regression test (1/2/4/8 ranks)
- [x] 10-seed 64×64 behavioral pilot
- [ ] 50–100 seed behavioral study
- [x] Strong scaling (full-scan policy, 1–64 ranks)
- [x] Weak scaling (full-scan policy, 1–64 ranks)
- [x] Expanding-search policy (identical moves, cost independent of grid size)
- [x] Strong/weak scaling with the expanding-search policy
- [ ] Final visualization suite
- [ ] Optional dynamic-goal / stale-information extension

## Contributors

**Julia Chun**

- GridWorld environment and agent-memory interface
- scripted exploration policy and serial baselines
- sharing-frequency experiments and behavioral metrics
- deterministic simulation semantics required for MPI reproducibility
- multi-seed experiments, analysis, and visualization

**Vaidehi**

- MPI rank decomposition and distributed execution
- `Allgatherv`-based delta communication
- Slurm integration and MPI regression infrastructure
- timing and strong/weak scaling infrastructure

Both collaborators contribute to integration, validation, interpretation, and final presentation.

## Technical Report

For the paper-style description, related work, methodology, current results, limitations, and planned scaling experiments, see [`REPORT.md`](REPORT.md).
