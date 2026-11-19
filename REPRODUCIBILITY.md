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
```

## MPI fixed-layout regression

```bash
sbatch run_scripts/mpi.sh
```

The expected behavioral results must be invariant to rank count `P = 1, 2, 4, 8`.

## 10-seed behavioral pilot

```bash
sbatch run_scripts/many_seeds_pilot.sh
```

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
