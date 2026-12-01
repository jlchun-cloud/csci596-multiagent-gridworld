# Parallel Multi-Agent GridWorld Search with MPI: Communication, Redundancy, and Scalability

## Abstract

Multi-agent search can reduce the time required to explore large environments, but only when agents coordinate effectively enough to avoid duplicating one another's work. This project studies the tradeoff between coordination benefit and communication cost in a distributed GridWorld search simulation. Multiple agents search for a hidden goal, maintain local explored-cell memory, and periodically exchange only newly generated observations. We vary the synchronization interval and measure goal-finding time, redundant exploration, logical communication volume, and MPI synchronization cost. The simulator is designed to be deterministic across MPI rank counts through round-synchronous state updates and per-agent random-number streams. A fixed-layout regression test produces identical behavior with 1, 2, 4, and 8 MPI ranks. In a preliminary 10-seed experiment on a 64×64 grid with 8 agents, mean redundancy decreases from 27.8% with no sharing to 4.2% when agents share every round; mean goal-finding time also decreases from 492.3 to 275.5 rounds, although individual seeds show that improved coordination does not guarantee faster discovery of a particular goal. On one 64-core node, strong scaling of the original full-grid-scan policy reaches a 48–49× speedup on 64 ranks (75–77% parallel efficiency). Synchronization excluding barrier wait is at most 1.5% of runtime, and most of the loss comes from ranks running at uneven speeds, whose cause we have not identified. An equivalent expanding-search implementation of the same policy makes identical moves at roughly 1/340 of the cost per agent. With it, the simulation scales almost perfectly without sharing (59× on 64 ranks), but with any sharing interval, merging globally shared updates takes 55–58% of runtime at 64 ranks and limits the speedup to 22–26×. Sharing less often barely helps, because every rank must still merge every observation once.

## 1. Introduction

Teams of autonomous agents can explore or search an environment in parallel, potentially covering more space than a single agent in the same amount of time. However, adding agents does not automatically produce efficient collective behavior. If agents do not know what their teammates have already searched, they may repeatedly visit the same regions. Sharing information can reduce this redundancy, but communication itself has a cost.

This project studies that tension in a deliberately simple environment where the communication and parallel-computing effects can be isolated. A team of scripted agents searches a 2D GridWorld for a hidden goal. Each agent maintains local explored-cell memory. At a configurable synchronization interval `K`, agents exchange newly generated observations with the rest of the team.

The project asks:

1. How does communication frequency affect redundant exploration and time-to-goal?
2. How much information must be exchanged to obtain those coordination benefits?
3. Does distributing the same simulation across more MPI ranks preserve the simulated behavior?
4. How do runtime, synchronization time, speedup, and efficiency scale with MPI rank count?

The first two questions concern multi-agent search behavior. The latter two connect the project directly to scientific computing and parallel performance analysis.

## 2. Related Work

### 2.1 Multi-robot exploration

Yamauchi's frontier-based multi-robot exploration work established an early decentralized model in which robots share information about the environment while maintaining their own maps and making independent navigation decisions. Burgard et al. later formalized coordinated target selection so that robots are encouraged to explore different regions rather than repeatedly pursuing overlapping targets.

These works motivate the central metric used here: **redundant exploration**. Our project does not attempt to outperform modern exploration planners; instead, it uses a simplified GridWorld to isolate how sharing frequency changes redundancy and communication cost.

### 2.2 Communication-constrained exploration

Recent multi-robot exploration research increasingly treats communication as a limited resource rather than assuming a free global map. Bayer and Faigl study decentralized exploration under low-bandwidth communication and show that coordination quality is strongly related to what information can be exchanged. Their work demonstrates a practical tradeoff between communication bandwidth and exploration performance in large underground environments.

URGE (Bi et al., 2026) similarly targets communication-efficient decentralized exploration. It uses a regionalized environmental representation and task allocation to promote spatially dispersed exploration. The reported results show both improved exploration efficiency and reduced redundant coverage while maintaining low communication overhead. This is closely related to our focus on the balance between shared environmental information and duplicate search effort.

### 2.3 Communication timing

Communication frequency is not the only relevant variable. *Don't Fire Together* (2026) shows that synchronized periodic communication can cause team beliefs to become stale in phase, leading robots to herd toward the same frontiers. Desynchronizing the timing of broadcasts can reduce sensing overlap even when the average broadcast rate is unchanged.

Our current implementation intentionally uses synchronized fixed-`K` communication because it provides a simple, controlled baseline. The results therefore provide a foundation for future experiments with staggered or event-triggered schedules.

### 2.4 Adaptive communication

MACE (Rossano, Lim, and How, 2026) explicitly evaluates whether establishing communication is worth its cost. Rather than communicating at a fixed interval, robots consider the benefit of information exchange relative to the effort required to reach communication opportunities.

This motivates a natural extension of our fixed-`K` experiments: adaptive communication in which agents communicate only when the expected reduction in redundant search is large enough to justify the communication cost.

### 2.5 Dynamic targets and stale information

DAPTP (Li et al., 2025) studies multi-robot search for dynamic targets and incorporates historical search information using a time-dependent representation. Previously searched regions can become relevant again as a moving target changes location.

Our observation records already include timestamps, so a future extension can study a silently moving goal and ask when old "empty" observations should be forgotten or refreshed.

### 2.6 Relation to this project

Prior work establishes that shared information, communication constraints, and communication timing all affect multi-robot exploration. The contribution of this class project is not a new state-of-the-art exploration algorithm. Instead, it builds a controlled distributed simulation that jointly studies:

- information-sharing frequency,
- redundant exploration,
- delta-only communication,
- deterministic MPI execution,
- and strong/weak parallel scaling.

This combination makes the project useful as a scientific-computing study of how a coordination mechanism interacts with distributed execution cost.

## 3. Problem Formulation

### 3.1 Environment

The environment is a `G × G` 2D grid. There are `N` agents and one hidden goal. Each agent can move one cell per round using the actions:

- up
- down
- left
- right

The environment currently contains no obstacles. An agent only receives a positive goal observation when it occupies the goal cell.

### 3.2 Local agent state

Each agent stores:

- its agent ID,
- current position,
- a local dictionary of visited cells,
- and a buffer of observations generated since the last synchronization.

An observation is represented conceptually as:

```text
(x, y, timestep, found_goal)
```

### 3.3 Search policy

The scripted policy identifies the nearest currently unknown cells according to Manhattan distance. If multiple cells are tied, one candidate is selected randomly but deterministically using a random-number stream seeded by:

```text
(seed, agent_id, round)
```

The agent then moves one step toward the chosen cell.

The policy has two implementations that make identical decisions. The original (`agents/scripted_policy.py`) scans every cell of the grid each round, so its cost per agent grows with grid area. The expanding search (`agents/ring_policy.py`, selected with `--policy ring`) checks cells at Manhattan distance 0, 1, 2, … from the agent and stops at the first distance that contains an unknown cell. It lists the tied candidates in the same order as the full scan, so the random tie-break selects the same cell. Its cost depends on how far the nearest unknown cell is, not on the grid size.

### 3.4 Shared information

Agents periodically share explored-cell information. The synchronization interval `K` defines how often this occurs.

- `K = None`: no sharing
- `K = 20`: synchronize every 20 rounds
- `K = 5`: synchronize every 5 rounds
- `K = 1`: synchronize every round

Only observations created since the previous synchronization are communicated. This delta-based approach avoids repeatedly transmitting the complete explored-cell history.

## 4. Deterministic Simulation Design

Parallel correctness requires that the simulated result not depend on the order in which MPI ranks execute.

The simulator therefore uses:

1. **Round-based time.** All observations produced in round `t` receive timestamp `t`.
2. **Two-phase updates.** All agents choose actions from the start-of-round state before any agent moves.
3. **Independent agent RNG streams.** Agent `i` is initialized from `(seed, agent_id)`.
4. **Independent goal RNG.** Goal generation uses a separate random stream.
5. **Deterministic random tie-breaking.** Equal policy choices use `(seed, agent_id, round)`.
6. **Deterministic winner rule.** If multiple agents reach the goal in the same round, the lowest agent ID is selected.

These choices make the simulation rank-invariant and enable meaningful serial-versus-MPI regression testing.

## 5. MPI Design

### 5.1 Rank decomposition

Global agent IDs are block-distributed across MPI ranks. For example, 8 agents across 4 ranks can be decomposed as:

```text
Rank 0: agents 0–1
Rank 1: agents 2–3
Rank 2: agents 4–5
Rank 3: agents 6–7
```

A rank may own zero agents when the number of ranks exceeds the number of simulated agents; this case is supported by the implementation.

### 5.2 Delta synchronization

Each rank packages newly generated observations into a compact structured NumPy array. Different ranks may generate different numbers of updates, so the implementation uses `MPI Allgatherv` to exchange variable-length arrays.

After synchronization, every rank updates its shared explored-cell set.

### 5.3 Global goal detection

Each rank checks whether one of its local agents has reached the goal. An `MPI Allreduce` with the `MIN` operation determines the globally lowest winning agent ID.

### 5.4 Timing

For scaling runs, `--fixed-rounds` makes the simulation ignore the goal and run exactly the requested number of rounds, so every rank count performs the same simulated work; the per-round goal-check `Allreduce` is skipped in this mode. With `--timing`, the MPI driver records per rank:

- total time of the main simulation loop (excluding setup and the final metric gather),
- compute time (choosing and applying moves),
- synchronization time (everything in a sync: barrier wait, packing, `Allgatherv`, and merging received cells),
- barrier wait at the start of each sync,
- goal-check time.

Every sync begins with a timed `MPI_Barrier` so that time spent waiting for slower ranks is reported separately from data exchange. The barrier moves no data and does not affect behavior. Runs without sharing have no sync and therefore no barrier, so their waiting time is not measured.

Runtimes are reported as the maximum over ranks, because the job is limited by its slowest rank. Compute time is also reported as the mean and minimum over ranks.

## 6. Metrics

### Behavioral metrics

**Goal round**  
Simulation round in which the first agent reaches the hidden goal.

**Unique team cells**  
Number of distinct cells visited by at least one agent.

**Duplicate exploration**  
Sum of per-agent distinct visited cells minus globally unique team cells.

**Redundancy fraction**  

```text
duplicate exploration / total per-agent distinct visited cells
```

### Communication metrics

**Sync events**  
Number of synchronization operations performed.

**Updates sent**  
Logical count of observation records exchanged. This is not equivalent to network bytes or MPI time.

### Parallel metrics

All are medians over repeated runs of the same configuration.

- **Runtime** `T(P)`: maximum over ranks of the main-loop time with `P` ranks.
- **Strong-scaling speedup** `S(P) = T(1) / T(P)` and **efficiency** `S(P) / P`.
- **Weak-scaling efficiency** `T(1) / T(P)`.
- **Communication share**: (sync time − barrier wait) / `T(P)`. Both times are maxima over ranks, so this is approximate. It includes packing and merging received cells, not only `Allgatherv`.
- **Wait share**: barrier wait / `T(P)`.
- **Load imbalance**: maximum / mean compute time over ranks; 1.0 is perfectly balanced.

## 7. Experiments and Current Results

### 7.1 Fixed-layout MPI regression

The fixed regression environment uses:

- 8×8 grid,
- 4 agents,
- fixed corner starts,
- fixed goal `(5, 3)`,
- seed 42.

Each communication condition was executed using 1, 2, 4, and 8 MPI ranks. The behavioral result was identical across rank counts for every communication condition.

| Sharing | Goal round | Winner | Unique cells | Duplicates | Syncs | Updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No sharing | 5 | 1 | 22 | 2 | 0 | 0 |
| `K = 20` | 5 | 1 | 22 | 2 | 1 | 4 |
| `K = 5` | 5 | 1 | 22 | 2 | 1 | 4 |
| `K = 1` | 5 | 1 | 24 | 0 | 5 | 20 |

This validates rank-invariant simulator behavior.

Two further regression tests compare full outputs exactly. On randomized 16×16 layouts with 8 agents (5 seeds × 4 sharing settings), MPI runs at `P = 1, 2, 3, 5, 8` match an independent serial reference implementation; `P = 3` and `P = 5` cover rank counts that do not divide the agents evenly. The same test with the expanding-search policy at `P = 1, 3, 8` also matches the full-scan serial reference. In `--fixed-rounds` mode, outputs at `P = 2, 3, 5, 8` match `P = 1`. A separate serial test on a Discovery compute node (`tests/test_ring_policy.py`) confirms that the two policy implementations choose identical actions in every round of 100 runs (5 grid sizes, 4 sharing settings, 5 seeds), including grids that become fully explored.

### 7.2 10-seed 64×64 behavioral pilot

The first nontrivial pilot uses:

- 64×64 grid,
- 8 agents,
- 10 random seeds,
- 4 communication conditions.

| Sharing | Mean goal round | Median goal round | Mean redundancy | Mean duplicates |
| --- | ---: | ---: | ---: | ---: |
| No sharing | 492.3 | 356.0 | 27.8% | 1605.7 |
| `K = 20` | 334.8 | 366.5 | 8.4% | 321.0 |
| `K = 5` | 307.4 | 306.5 | 6.5% | 230.8 |
| `K = 1` | 275.5 | 278.0 | 4.2% | 134.5 |

The strongest trend is the decrease in redundant exploration as communication becomes more frequent. Goal-finding time also decreases on average, but individual seeds vary substantially.

This matters because a more coordinated team can still happen to take a longer route to one specific randomly placed goal. Therefore, coordination quality and time-to-goal should be analyzed separately rather than treating them as interchangeable metrics.

### 7.3 Strong scaling (full-scan policy)

**Setup.** 256×256 grid, 128 agents, seed 0, 150 rounds with `--fixed-rounds`, using `P = 1, 2, 4, …, 64` ranks on one node of USC Discovery (2 × 32-core AMD EPYC 7513, Open MPI 5.0.5). Each rank was bound to one core, and the job requested all 64 cores of the node. The workload was chosen with a single-rank calibration run so that `P = 1` takes about two minutes. Each configuration was run 3 times, with repetitions interleaved across all `P` and `K`. The behavioral output was identical at every rank count.

| `P` | No sharing | `K = 20` | `K = 5` | `K = 1` |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 100% | 100% | 100% | 100% |
| 2 | 99.0% | 85.6% | 98.7% | 97.6% |
| 4 | 96.8% | 87.3% | 100.0% | 92.2% |
| 8 | 83.3% | 87.6% | 98.5% | 87.1% |
| 16 | 82.8% | 86.5% | 86.5% | 87.2% |
| 32 | 84.5% | 85.8% | 86.1% | 85.4% |
| 64 | 75.1% | 77.0% | 76.3% | 77.1% |
| `T(1)` | 122.5 s | 124.6 s | 125.3 s | 127.7 s |
| `T(64)` | 2.55 s | 2.53 s | 2.57 s | 2.59 s |
| Speedup at 64 | 48.0× | 49.3× | 48.8× | 49.3× |

*Table: strong-scaling parallel efficiency, median of 3 runs.*

![Strong scaling efficiency](figures/strong_efficiency.png)

**Communication is cheap on one node.** At `P = 64`, the communication share is 0.35% for `K = 20`, 0.67% for `K = 5`, and 1.47% for `K = 1`. It grows with `P` and with sharing frequency, but it never limits the speedup in this experiment. Ranks share one node's memory, so this does not show what communication would cost between nodes.

![Strong scaling communication share](figures/strong_comm_fraction.png)

**Most of the loss comes from load imbalance, and at up to 16 ranks it is not caused by uneven work.** For `P ≥ 16`, the median maximum rank compute time is 11–20% above the mean (load imbalance 1.11–1.20), and ranks spend 12–16% of the runtime waiting at the barrier, for every sharing setting. The runs without sharing show the same imbalance (1.20 at `P = 64`) but have no barrier to measure the wait.

The simulation is deterministic, so the three repetitions of a configuration perform exactly the same work; their behavioral outputs are identical. Yet at `P = 2–16` the same configuration was sometimes balanced and sometimes not.

| Configuration | Repetition 1 | Repetition 2 | Repetition 3 |
| --- | ---: | ---: | ---: |
| `K = 20`, `P = 2` | 1.088 | 1.076 | 1.003 |
| `K = 5`, `P = 4` | 1.002 | 1.112 | 1.003 |
| `K = 5`, `P = 8` | 1.006 | 1.154 | 1.012 |
| `K = 1`, `P = 16` | 1.135 | 1.111 | 1.023 |

*Table: load imbalance (maximum / mean compute time) in repeated runs with identical work.*

Because the work is identical, these differences come from how fast the ranks ran, not from how the work was divided. The balanced runs also show that the division itself is even to within about 2% up to `P = 16`. When imbalance occurred at `P = 2`, one rank's compute took 14–19% longer than the other's (71–74 s versus about 62 s). At `P = 32` and `P = 64`, every run was imbalanced (1.11–1.20), so uneven work cannot be ruled out there. We did not identify the cause; candidates include core placement, operating-system activity, and memory or clock-frequency effects. Diagnosing it would require per-rank timing together with the core each rank ran on.

![Strong scaling wait share](figures/strong_wait_fraction.png)

**All ranks also slow down at 64.** Without sharing, the mean compute time per rank at `P = 64` is 11% above the ideal `T(1)/64`, and even the fastest rank takes 2.04–2.05 s against an ideal of 1.91 s, about 7% longer. With every core of the node busy, shared memory bandwidth, cache, or clock-frequency effects are plausible causes; we did not test them.

**Differences between sharing settings at small `P` are run-to-run variation.** Examples are `K = 20` at 86% versus `K = 5` at 99% at `P = 2`. These follow from which repetitions happened to be imbalanced (table above), so with 3 repetitions they should not be read as an effect of `K`.

### 7.4 Weak scaling (full-scan policy)

**Setup.** 8 agents per rank (8 to 512 agents), 100 rounds, 3 repetitions, on the same kind of node. The grid is held fixed at 256×256 because the full-scan cost per agent grows with grid area: growing the grid would also grow the work per rank. Weak-scaling efficiency is `T(1) / T(P)`.

| `P` | No sharing | `K = 20` | `K = 5` | `K = 1` |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 101.1% | 101.0% | 99.3% | 97.7% |
| 4 | 100.4% | 98.5% | 99.5% | 97.2% |
| 8 | 85.4% | 84.8% | 84.0% | 85.4% |
| 16 | 86.7% | 84.6% | 84.7% | 83.2% |
| 32 | 85.8% | 86.0% | 83.8% | 82.0% |
| 64 | 79.1% | 75.1% | 70.9% | 67.5% |

*Table: weak-scaling efficiency, median of 3 runs. `T(1)` is 5.1–5.3 s.*

![Weak scaling efficiency](figures/weak_efficiency.png)

Efficiency is close to 100% up to `P = 4`, then drops to 84–85% at `P = 8` and stays at 82–87% through `P = 32`. At `P = 8` the barrier wait rises from at most 2.5% of the runtime to 13–15%, which matches the rank-speed imbalance seen in strong scaling. As there, the imbalance varies between repetitions that perform identical work. For example, `K = 5` at `P = 8` had imbalance 1.008, 1.110, and 1.136 in its three repetitions, and the no-sharing runs at `P = 16` had 1.216, 1.120, and 1.025. Communication stays below 1% of runtime at every `P`.

At `P = 64`, more frequent sharing costs more: efficiency is 79.1% without sharing and 67.5% with `K = 1`. This difference is almost entirely compute, not communication. With `K = 1`, mean compute per rank at `P = 64` is 33% above `P = 1`, compared with 9% without sharing. Even the fastest rank is 27–28% slower than at `P = 1` with `K = 1`, against about 4% without sharing, so the extra cost is paid by every rank rather than caused by imbalance. Most of it appears between `P = 32` and `P = 64`: at `P = 32`, the fastest `K = 1` rank is only about 5% slower than at `P = 1`. A likely reason is that the shared explored-cell set grows with the total number of agents, and the full-scan policy merges it with the agent's own visited cells for every agent in every round. Per-agent cost therefore rises with `P` when sharing is frequent. However, the jump between `P = 32` and `P = 64` is larger than the growth of the shared set alone would suggest (from about 24,500 to 45,000 cells), so cache or memory effects may also contribute. Neither explanation was isolated.

### 7.5 Expanding-search policy

**Validation.** The expanding search (Section 3.3) chooses the same action as the full scan in every round of 100 serial runs. Under MPI at `P = 1, 3, 8`, it produces output identical to the full-scan serial reference on every randomized regression layout (Section 7.1).

**Cost.** On Discovery, the full scan costs about 6.4 ms per agent per round at 256×256 (`T(1)` of the strong-scaling run divided by 128 agents × 150 rounds). The expanding search costs 18.2–18.7 µs per agent per round in the single-rank calibration below, which stays flat while the grid area grows 32-fold, from 1024² to 5792². It was not run at 256×256 on the cluster. Assuming the same cost there, the expanding search is roughly 340× cheaper than the full scan at that size, and the gap widens as the grid grows. Because cost per agent no longer depends on grid area, weak scaling can now grow the grid with the number of agents at constant density, as in fixed-density particle simulations.

**Single-rank calibration.** All runs use 150 rounds, seed 0, and 1 agent per 512 cells.

| Agents | Grid | `T`, no sharing | `T`, `K = 1` | Sync per round, `K = 1` | Peak memory, `K = 1` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1024² | 5.6 s | 5.8 s | 1.4 ms | 408 MB |
| 4,096 | 1448² | 11.4 s | 12.2 s | 2.9 ms | 621 MB |
| 8,192 | 2048² | 22.8 s | 24.5 s | 5.8 ms | 1,049 MB |
| 16,384 | 2896² | 45.4 s | 48.6 s | 11.6 ms | 1,881 MB |
| 32,768 | 4096² | 92.0 s | 94.9 s | 23.2 ms | 3,543 MB |
| 65,536 | 5792² | 181.4 s | 196.4 s | 47.4 ms | 6,882 MB |

Runtime, sync time, and memory all grow in proportion to the number of agents. At every size, sharing every round raised coverage after 150 rounds from 25.1% to 28.2% of the grid.

**Prediction.** At every sync, each rank receives and merges every agent's new cells, so per-rank sync time is proportional to the total number of agents and does not shrink as `P` grows. Compute time does shrink. For `K = 1` at `P = 64`, sync / (compute / 64 + sync) is about 70% at every size above. That predicts a strong-scaling speedup with `K = 1` of about 20×. In weak scaling, per-rank sync grows in proportion to `P`, which predicts a `K = 1` efficiency of roughly 30% at `P = 64`.

**Strong scaling.** 4096×4096 grid, 32,768 agents (512 per rank at `P = 64`), 150 rounds, 3 repetitions, on the same kind of node as Section 7.3, with memory requested per job (120 GB).

| `P` | No sharing | `K = 20` | `K = 5` | `K = 1` |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 101.8% | 99.9% | 99.0% | 99.2% |
| 4 | 101.0% | 96.6% | 94.6% | 92.1% |
| 8 | 100.8% | 89.0% | 86.8% | 85.1% |
| 16 | 97.8% | 75.8% | 73.8% | 72.2% |
| 32 | 98.9% | 60.3% | 56.8% | 53.3% |
| 64 | 92.2% | 40.8% | 37.2% | 35.0% |
| `T(1)` | 91.1 s | 96.5 s | 95.8 s | 96.4 s |
| `T(64)` | 1.54 s | 3.70 s | 4.02 s | 4.30 s |
| Speedup at 64 | 59.0× | 26.1× | 23.8× | 22.4× |
| Communication share at 64 | — | 55.0% | 56.8% | 58.2% |

*Table: strong-scaling parallel efficiency with the expanding search, median of 3 runs.*

![Strong scaling efficiency, expanding search](figures/ring/strong_efficiency.png)

**Weak scaling.** 512 agents per rank, with the grid growing so that density stays at 1 agent per 512 cells (512² at `P = 1` to 4096² at `P = 64`), 150 rounds, 5 repetitions. `T(1)` is 1.36–1.43 s.

| `P` | No sharing | `K = 20` | `K = 5` | `K = 1` |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 99.9% | 97.1% | 96.8% | 97.3% |
| 4 | 99.9% | 92.2% | 90.8% | 92.1% |
| 8 | 98.8% | 83.5% | 84.6% | 84.3% |
| 16 | 96.7% | 71.5% | 68.3% | 69.0% |
| 32 | 96.6% | 56.1% | 52.9% | 45.7% |
| 64 | 89.0% | 37.6% | 34.9% | 33.7% |
| Communication share at 64 | — | 55.1% | 56.9% | 58.4% |

*Table: weak-scaling efficiency with the expanding search, median of 5 runs.*

![Weak scaling efficiency, expanding search](figures/ring/weak_efficiency.png)

**Without sharing, the simulation now scales almost perfectly.** Strong scaling reaches 59× on 64 ranks (92% efficiency), and weak efficiency is 89% at `P = 64` with the grid growing 64-fold in area. Load imbalance stays at 1.00–1.06 in both experiments, far below the 1.11–1.20 seen with the full scan, and barrier wait in the sharing runs is at most 6.8% of runtime. We did not investigate why the imbalance is so much smaller with this policy.

**With any sharing, synchronization dominates.** At `P = 64`, synchronization excluding barrier wait takes 55–58% of runtime for every sharing interval. Strong speedup falls to 22–26× and weak efficiency to 34–38%. For `K = 1`, the results are close to the prediction: 22.4× against about 20×, and 33.7% against about 30%. The measured speedup is a little better than predicted, probably because part of the sync time, packing each rank's own new cells, does shrink with `P`.

**Sharing less often barely helps.** `K = 20` synchronizes 20 times less often than `K = 1` but reaches only 26.1× instead of 22.4×. Each new cell is sent once whatever `K` is; `K` only changes how many are batched into each exchange. Over a run, every rank therefore still receives and merges an observation from every agent for every round. The cost is set by the total number of observations each rank must merge, not by how often the ranks synchronize.

## 8. Discussion

The pilot results support the expected coordination benefit of sharing explored-cell information: redundancy falls markedly as communication becomes more frequent. However, the effect on goal discovery is not monotonic for every seed. This suggests that the main scientific conclusion should distinguish between:

- **coverage efficiency / coordination**, for which sharing appears consistently beneficial; and
- **time to a specific hidden goal**, which depends on the path induced by the policy and the random goal location.

The final systems question is whether the behavioral gains remain worthwhile when actual MPI synchronization cost is included. The project therefore intentionally separates algorithmic benefit from computational speedup.

With the full-scan policy, the answer on one node is clearly yes: sharing every round costs under 1.5% of runtime in strong scaling, and all four sharing settings reach the same 48–49× speedup on 64 ranks. That result depends on how expensive the policy is, however. The full scan does so much work per agent that synchronization is small by comparison. Replacing it with the equivalent expanding search removes about 99.7% of the compute per agent while using the same synchronization code. The relative cost of sharing then rises sharply: at 64 ranks, synchronization takes over half the runtime, and speedup falls from 59× without sharing to 22–26× with it. Under global sharing, every rank must process every agent's updates, a cost that adding ranks cannot reduce. Sharing less often does not reduce it either, since the same observations are merged in larger batches. Reducing it requires restricting who receives each update, such as range-limited sharing combined with a spatial decomposition that keeps nearby agents on the same or neighboring ranks.

## 9. Limitations

The current environment is intentionally simplified:

- no obstacles,
- perfect localization,
- perfect communication at synchronization points,
- one static hidden goal,
- scripted rather than learned search policy,
- no explicit network latency or packet loss model.

The current `updates_sent` metric counts logical observations, not actual bytes transmitted. Strong/weak scaling experiments must rely on measured MPI time rather than this count alone.

Limitations of the scaling study:

- All runs used a single 64-core node, so communication went through shared memory; costs between nodes were not measured.
- Each configuration was repeated only 3 times and used one seed.
- The cause of the uneven rank speeds was not identified, and only the maximum, mean, and minimum compute time per run were recorded, not per-rank times.
- The communication share is a difference of maxima over ranks and includes Python-side packing and merging, so it is an approximation of time spent in MPI.
- The simulator is written in Python. Explored cells are stored as sets of coordinate pairs, which uses far more memory than a bitmap; at 32,768 agents a single rank needs about 3.5 GB.
- Weak scaling with the full-scan policy held the grid fixed, so agent density grew with `P`.

## 10. Future Work

Possible extensions include:

1. **Adaptive communication:** choose when to communicate rather than using fixed `K`.
2. **Desynchronized communication:** stagger agent/rank communication schedules.
3. **Selective communication:** transmit only high-value observations under a fixed byte budget.
4. **Dynamic goal:** move the goal silently so that old negative observations become stale.
5. **Staleness-aware forgetting:** decay confidence in old observations over time.
6. **Obstacles / realistic maps:** introduce more meaningful path-planning structure.
7. **Learned communication:** replace the fixed observation representation with a learned protocol.
8. **Range-limited communication:** agents receive updates only from agents within a radius, as with real robot radios.
9. **Spatial decomposition:** assign agents to ranks by location, as in parallel molecular dynamics, so that range-limited sharing needs only neighbor exchanges instead of a global `Allgatherv`.
10. **Compact shared map:** store shared cells as a bitmap or occupancy grid instead of a Python set, reducing memory and merge cost.
11. **Multi-node runs and per-rank timing:** measure communication across nodes and diagnose the rank-speed imbalance.

## 11. Reproducibility

Environment and execution instructions are provided in:

- `environment.yml`
- `requirements.txt`
- `env.sh` (USC Discovery)
- `REPRODUCIBILITY.md`

Behavioral summaries and preliminary plots are stored under `results/` and `figures/`.

## 12. Contribution Split

### Julia Chun

- GridWorld environment and agent-memory interface
- scripted search policy and serial baselines
- sharing-frequency experiments and behavioral metrics
- deterministic round semantics / rank-invariant simulation changes
- multi-seed behavioral experiments
- analysis and visualization

### Vaidehi

- MPI rank decomposition
- variable-length delta synchronization using `Allgatherv`
- distributed goal detection
- Slurm integration
- MPI regression and timing/scaling infrastructure

Both contributors participate in integration, validation, experiment design, interpretation, and presentation.

## References

1. B. Yamauchi, “Frontier-Based Exploration Using Multiple Robots,” *Proceedings of the Second International Conference on Autonomous Agents*, 1998.
2. W. Burgard, M. Moors, C. Stachniss, and F. E. Schneider, “Coordinated Multi-Robot Exploration,” *IEEE Transactions on Robotics*, vol. 21, no. 3, 2005.
3. J. Bayer and J. Faigl, “Decentralized multi-robot exploration under low-bandwidth communications,” *Autonomous Robots*, vol. 50, article 7, 2026. DOI: 10.1007/s10514-025-10234-3.
4. Q. Bi, X. Zhang, S. Zhang, Q. Dong, and J. Yuan, “URGE: Efficient Decentralized Multirobot Exploration Guided by Unknown Regions Under Limited Communication,” *IEEE Transactions on Robotics*, vol. 42, pp. 3028–3047, 2026. DOI: 10.1109/TRO.2026.3714659.
5. “Don’t Fire Together: Desynchronised Communication Scheduling for Bandwidth-Limited Multi-Robot Exploration,” *Sensors*, 2026.
6. B. Rossano, J. Lim, and J. P. How, “Communication-Constrained Multi-Robot Exploration With Adaptive Communication Windows,” 2026.
7. M. Li, Y. Tao, X. Cao, and P. Lu, “DAPTP: Distributed Awareness Planner using Time Potential for dynamic target search,” *Robotics and Autonomous Systems*, 2025. DOI: 10.1016/j.robot.2025.105010.
