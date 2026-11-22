# Parallel Multi-Agent GridWorld Search with MPI: Communication, Redundancy, and Scalability

## Abstract

Multi-agent search can reduce the time required to explore large environments, but only when agents coordinate effectively enough to avoid duplicating one another's work. This project studies the tradeoff between coordination benefit and communication cost in a distributed GridWorld search simulation. Multiple agents search for a hidden goal, maintain local explored-cell memory, and periodically exchange only newly generated observations. We vary the synchronization interval and measure goal-finding time, redundant exploration, logical communication volume, and MPI synchronization cost. The simulator is designed to be deterministic across MPI rank counts through round-synchronous state updates and per-agent random-number streams. A fixed-layout regression test produces identical behavior with 1, 2, 4, and 8 MPI ranks. In a preliminary 10-seed experiment on a 64×64 grid with 8 agents, mean redundancy decreases from 27.8% with no sharing to 4.2% when agents share every round; mean goal-finding time also decreases from 492.3 to 275.5 rounds, although individual seeds show that improved coordination does not guarantee faster discovery of a particular goal. Ongoing work evaluates these effects over more seeds and characterizes strong and weak MPI scaling.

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

The MPI driver records:

- total elapsed time per rank,
- synchronization time per rank,
- logical synchronization count,
- and logical observation-update count.

The maximum rank time is used for parallel-runtime analysis because the distributed job is limited by its slowest rank.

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

The final scaling study will report:

- wall-clock runtime,
- synchronization time,
- speedup,
- parallel efficiency,
- communication fraction.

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

### 7.3 Strong scaling — pending

The strong-scaling experiment will hold the simulated problem fixed while increasing MPI rank count. A sufficiently large workload will be chosen so that MPI startup overhead does not dominate the measurement.

Planned measurements:

```text
P = 1, 2, 4, 8, ...
fixed grid size
fixed agent count
fixed seed/workload
fixed number of simulation rounds
```

The scaling runs should use a fixed round count rather than stopping at goal discovery so that each rank count performs the same simulated workload.

### 7.4 Weak scaling — pending

The weak-scaling experiment will increase the total problem size as MPI rank count grows while keeping approximate work per rank constant. Candidate scaling dimensions include agent count and grid area.

## 8. Discussion

The pilot results support the expected coordination benefit of sharing explored-cell information: redundancy falls markedly as communication becomes more frequent. However, the effect on goal discovery is not monotonic for every seed. This suggests that the main scientific conclusion should distinguish between:

- **coverage efficiency / coordination**, for which sharing appears consistently beneficial; and
- **time to a specific hidden goal**, which depends on the path induced by the policy and the random goal location.

The final systems question is whether the behavioral gains remain worthwhile when actual MPI synchronization cost is included. The project therefore intentionally separates algorithmic benefit from computational speedup.

## 9. Limitations

The current environment is intentionally simplified:

- no obstacles,
- perfect localization,
- perfect communication at synchronization points,
- one static hidden goal,
- scripted rather than learned search policy,
- no explicit network latency or packet loss model.

The current `updates_sent` metric counts logical observations, not actual bytes transmitted. Strong/weak scaling experiments must rely on measured MPI time rather than this count alone.

## 10. Future Work

Possible extensions include:

1. **Adaptive communication:** choose when to communicate rather than using fixed `K`.
2. **Desynchronized communication:** stagger agent/rank communication schedules.
3. **Selective communication:** transmit only high-value observations under a fixed byte budget.
4. **Dynamic goal:** move the goal silently so that old negative observations become stale.
5. **Staleness-aware forgetting:** decay confidence in old observations over time.
6. **Obstacles / realistic maps:** introduce more meaningful path-planning structure.
7. **Learned communication:** replace the fixed observation representation with a learned protocol.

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
