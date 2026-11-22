# Project Outline

## Working title

Parallel Multi-Agent GridWorld Search with MPI: Communication, Redundancy, and Scalability

## Core question

When does information sharing improve cooperative search enough to justify the communication and synchronization cost of a distributed MPI implementation?

## Behavioral experiments

- no sharing vs. fixed communication intervals
- time-to-goal
- redundant exploration
- unique coverage
- logical update count
- multiple random seeds

## Parallel experiments

### Correctness

- fixed 8×8 layout
- P = 1, 2, 4, 8
- exact rank-invariant behavior

### Strong scaling

- fixed grid / agents / rounds
- vary MPI ranks
- total time, sync time, speedup, efficiency

### Weak scaling

- fixed approximate work per rank
- increase grid/agents with rank count
- total time and communication fraction

## Visualization

- grid trajectories / explored regions
- redundancy vs. communication interval
- goal-round distribution vs. communication interval
- speedup / parallel efficiency
- communication fraction vs. rank count

## Optional extension

Dynamic goal with stale shared information and time-aware forgetting.
