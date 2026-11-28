# Reproducibility

## Local Python setup

The code targets Python 3.11.

```bash
conda env create -f environment.yml
conda activate csci596-gridworld
```

or install the Python packages directly:

```bash
python -m pip install -r requirements.txt
```

For MPI runs, the installed `mpi4py` must be compatible with the MPI runtime used to launch the job.

## USC Discovery setup

The tested Discovery configuration uses:

```text
gcc/13.3.0
openmpi/5.0.5
Python 3.11
mpi4py 4.1.2
```

The helper script `env.sh` loads the MPI modules, activates the project Conda environment, limits BLAS/OpenMP threads, and sets `PYTHONPATH`.

```bash
source env.sh
```

Verify:

```bash
which python
which mpicc
python -c "import mpi4py; print(mpi4py.__version__)"
python -c "from mpi4py import MPI; print(MPI.Get_library_version())"
```

## Serial regression

```bash
PYTHONPATH=. python tests/test_sharing.py
PYTHONPATH=. python tests/test_ring_policy.py
```

`test_ring_policy.py` checks that the expanding-search policy (`--policy ring`, below) makes exactly the same moves as the full-grid scan in 100 serial runs.

## Experiment scripts

All Slurm scripts are in `run_scripts/` and should be submitted from the repository root.

| Script | Purpose | Output |
| --- | --- | --- |
| `regression_fixed.sl` | Fixed 8×8 layout, 4 agents, `P = 1, 2, 4, 8` | `regression_fixed_JOBID.out` |
| `regression_random.sl` | Random 16×16 layouts, 8 agents, 5 seeds; MPI vs. serial reference at `P = 1, 2, 3, 5, 8`, plus `--policy ring` at `P = 1, 3, 8` | `regression_random_JOBID.out`, `regression_random_out/` |
| `regression_fixed_rounds.sl` | `--fixed-rounds` mode (used for scaling); `P = 2, 3, 5, 8` vs. `P = 1` | `regression_fixed_rounds_JOBID.out`, `regression_fixed_rounds_out/` |
| `calibrate_workload.sl` | Single-rank timing of candidate scaling workloads | `calibrate_JOBID.out`, `calibrate_out/` |
| `calibrate_ring.sl` | Single-rank timing, sync cost and peak memory of larger workloads for `--policy ring` | `calibrate_ring_JOBID.out`, `calibrate_ring_out/` |
| `strong_scaling.sl` | Strong scaling: 256×256, 128 agents, 150 rounds, `P = 1…64`, 3 reps | `strong_JOBID.out` |
| `weak_scaling.sl` | Weak scaling: 256×256, 8 agents/rank, 100 rounds, `P = 1…64`, 3 reps | `weak_JOBID.out` |
| `strong_scaling_ring.sl` | Strong scaling, `--policy ring`: 4096×4096, 32768 agents, 150 rounds, `P = 1…64`, 3 reps | `strong_ring_JOBID.out` |
| `weak_scaling_ring.sl` | Weak scaling, `--policy ring`: 512 agents/rank, grid grows with `P` (512 cells/agent), 150 rounds, 5 reps | `weak_ring_JOBID.out` |
| `many_seeds_pilot.sh` | 10-seed behavioral pilot (64×64, 8 agents) | `manyseed_pilot_JOBID.out` |
| `many_seeds_50.sh` | 50-seed behavioral study (64×64, 8 agents) | `manyseed_50_JOBID.out` |

## MPI regression tests

Fixed layout:

```bash
sbatch run_scripts/regression_fixed.sl
```

The behavioral results must be identical for every rank count `P = 1, 2, 4, 8`.

Randomized layouts against the serial reference (`tests/test_serial_reference.py`):

```bash
sbatch run_scripts/regression_random.sl
```

Each rank count prints `PASS (identical to serial)` when its sorted output matches the serial run exactly. `P = 3` and `P = 5` cover rank counts that do not divide the number of agents evenly. The `ring P=...` lines run the expanding-search policy under MPI against the same full-scan serial reference.

Fixed-rounds mode:

```bash
sbatch run_scripts/regression_fixed_rounds.sl
```

The serial reference has no fixed-rounds mode, so each `P` is compared against `P = 1`.

The default output of `mpi_search.run_gridworld_mpi` contains only behavioral fields so that these comparisons are exact. Timing fields are printed only with `--timing`.

## Behavioral experiments

10-seed pilot:

```bash
sbatch run_scripts/many_seeds_pilot.sh
```

50-seed study:

```bash
sbatch run_scripts/many_seeds_50.sh
```

Both run on one MPI rank. Because the simulator is rank-invariant (see the regression tests above), the behavioral results do not depend on the rank count.

After the Slurm job finishes, summarize an output file with:

```bash
python analysis/summarize_results.py manyseed_pilot_JOBID.out \
  --raw-csv results/behavioral_pilot_raw.csv \
  --summary-csv results/behavioral_pilot_summary.csv
```

Generate plots:

```bash
python analysis/plot_behavior.py results/behavioral_pilot_summary.csv
```

## Scaling methodology

For strong/weak scaling, do not use the tiny 8×8 regression workload. Choose a workload large enough that MPI startup overhead does not dominate.

Strong-scaling runs should keep the simulated workload fixed while varying MPI ranks. For clean timing, use a fixed number of rounds rather than stopping at goal discovery.

Weak-scaling runs should keep approximate work per rank constant while increasing total problem size with rank count.

### Scaling flags

`mpi_search.run_gridworld_mpi` provides these flags for timing runs:

- `--fixed-rounds`: ignore the goal and run exactly `--max-rounds` rounds, so every rank count performs the same simulated work. The per-round goal-check `allreduce` is skipped in this mode.
- `--timing`: add timing fields (and `policy`) to the JSON output.
- `--policy {scan,ring}`: how each agent finds its nearest unexplored cell. `scan` (default, `agents/scripted_policy.py`) checks every cell of the grid. `ring` (`agents/ring_policy.py`) checks cells at distance 0, 1, 2, … and stops at the first distance with an unexplored cell. Both make identical moves and give identical behavioral results, but `ring` costs about the same per agent at any grid size, while `scan` grows with grid area. Timings from the two are not comparable.

The existing strong/weak scaling results (`results/{strong,weak}_scaling.csv`) were measured with `scan`. With `ring`, compute per agent-round is several hundred times smaller, so a much larger workload is needed and the calibration should be rerun.

Timing fields (seconds, maximum over ranks unless noted):

| Field | Meaning |
| --- | --- |
| `time_total_max` | Main simulation loop, excluding setup and final metric gathering |
| `time_compute_max` / `_mean` / `_min` | Choosing and applying moves on each rank |
| `time_sync_max` | All synchronization: barrier wait, `Allgatherv`, and merging shared cells |
| `time_wait_max` | Barrier wait at the start of each sync (load imbalance) |
| `time_goalcheck_max` | Per-round goal-check `allreduce` (0 with `--fixed-rounds`) |
| `load_imbalance` | `time_compute_max / time_compute_mean`; 1.0 is perfectly balanced |

Communication time excluding imbalance wait is `time_sync_max − time_wait_max`.

Every sync begins with a timed `MPI_Barrier` so that waiting for slower ranks is reported separately from communication. The barrier exchanges no data and does not affect behavioral results.

### Choosing a workload

```bash
sbatch run_scripts/calibrate_workload.sl
```

This runs each candidate grid size and agent count for 50 rounds on one rank and prints seconds per round and grid coverage. The scripted policy scans the whole grid every round, so the cost per round is roughly constant and the full-run time can be estimated as seconds per round × rounds. Choose a workload that takes about 1–3 minutes on one rank, has at least as many agents as the largest rank count, and does not fully explore the grid within the run.

### Analyzing scaling runs

```bash
python analysis/scaling.py strong strong_JOBID.out --csv results/strong_scaling.csv --outdir figures
python analysis/scaling.py weak   weak_JOBID.out   --csv results/weak_scaling.csv   --outdir figures

# --policy ring runs: separate CSVs and figure folder so the full-scan results are kept
python analysis/scaling.py strong strong_ring_JOBID.out --csv results/strong_scaling_ring.csv --outdir figures/ring
python analysis/scaling.py weak   weak_ring_JOBID.out   --csv results/weak_scaling_ring.csv   --outdir figures/ring
```

In `weak_scaling_ring.sl` the grid grows with `P` so that agent density stays constant (the ring policy's cost per agent does not depend on grid size). The ring scaling scripts request memory per job (`--mem=120G`) rather than per CPU, because the one-rank run of the largest problem needs about 3.5 GB.

The script reads every `--timing` JSON line in the given files, takes the median over repeated runs of the same `(K, P)`, and prints a summary table. Strong-scaling speedup is `T(P0)·P0 / T(P)` relative to the smallest rank count `P0` (normally 1); efficiency is speedup / `P`. Weak-scaling efficiency is `T(P0) / T(P)`. It refuses to mix different problem sizes (strong) or different agents-per-rank (weak); use `--grid`, `--agents`, `--rounds`, or `--policy` to select one experiment from a mixed file. Runs without a `policy` field (from before the flag existed) count as `scan`.

Figures written: `{strong,weak}_runtime.png`, `strong_speedup.png`, `{strong,weak}_efficiency.png`, `{strong,weak}_comm_fraction.png`, `{strong,weak}_wait_fraction.png`.
