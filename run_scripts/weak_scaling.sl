#!/bin/bash
#SBATCH --account=anakano_429
#SBATCH --partition=epyc-64
#SBATCH --constraint=epyc-7513
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=01:00:00
#SBATCH --output=weak_%j.out

# Weak scaling: constant agents per rank, vary MPI ranks.
# The grid is held FIXED: per-agent cost grows with grid area (the policy
# scans every cell each round), so growing the grid would grow per-rank work.
# Workload from calibrate_workload.sl: ~6.4 ms per agent-round at 256x256
# => ~5 s per run at every P.
#
# Analyze:
#   python analysis/scaling.py weak weak_JOBID.out \
#       --csv results/weak_scaling.csv --outdir figures

GRID=256
AGENTS_PER_RANK=8
ROUNDS=100
REPS=3
RANKS="1 2 4 8 16 32 64"

source env.sh
export PYTHONPATH=.

echo "job started $(date) on $(hostname)  python=$(command -v python)"
echo "weak: grid=$GRID agents/rank=$AGENTS_PER_RANK rounds=$ROUNDS reps=$REPS ranks=[$RANKS]"

for REP in $(seq 1 $REPS); do
  for P in $RANKS; do
    AGENTS=$((AGENTS_PER_RANK * P))
    for K in "" "--K 20" "--K 5" "--K 1"; do
      echo "rep=$REP P=$P agents=$AGENTS K=[$K] $(date +%T)"
      srun -n $P --cpu-bind=cores python -m mpi_search.run_gridworld_mpi \
        --grid $GRID --agents $AGENTS --seed 0 --max-rounds $ROUNDS \
        --fixed-rounds --timing $K
    done
  done
done

echo "job finished $(date)"
