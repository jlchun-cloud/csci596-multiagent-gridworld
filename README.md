# Multi-Agent Gridworld Exploration

CSCI 596 Scientific Computing and Visualization project. Four agents
search an 8 × 8 grid for a fixed goal. The experiment compares independent
search with sharing newly visited cells every K rounds.

## Run the baseline

From the repository root, use Python 3 with NumPy installed.

    PYTHONPATH=. python tests/test_sharing.py

On Discovery, activate the project environment first.

    conda activate /project2/anakano_429/jlchun/conda_envs/csci596-gridworld

## Fixed-layout results

| Sharing interval | Goal round | Unique cells | Duplicate exploration | Redundancy | Sync events | Updates sent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No sharing | 43 | 52 | 123 | 70.3% | 0 | 0 |
| K = 20 | 35 | 52 | 89 | 63.1% | 2 | 84 |
| K = 5 | 24 | 53 | 46 | 46.5% | 5 | 84 |
| K = 1 | 12 | 45 | 2 | 4.3% | 12 | 48 |

Duplicate exploration is the sum of each agent's distinct visited cells
minus the number of distinct cells visited by the team. Redundancy is
that difference divided by the sum. Updates sent counts observation
records shared in the serial simulator. Each trial stops at first goal
discovery, so the policies have different amounts of time to send updates.

## Code and planned experiments

The environment is in `env/`, agent behavior is in `agents/`, and
runnable examples are in `tests/`. Planned work includes seeded trials
on larger grids, exploration visualizations, and MPI scaling.
