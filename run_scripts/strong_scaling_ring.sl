#!/bin/bash
#SBATCH --account=anakano_429
#SBATCH --partition=epyc-64
#SBATCH --constraint=epyc-7513
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=strong_ring_%j.out

# Strong scaling with the expanding-search policy (--policy ring).
# Workload from calibrate_ring.sl: 4096x4096, 32768 agents (1 agent per 512
# cells, as in strong_scaling.sl), ~92 s per P=1 run, ~3.5 GB at P=1.
#
# Memory is requested per job (--mem), not per CPU: with --mem-per-cpu=2G a
# one-rank step would be limited to 2 GB and the P=1 run would not fit.
#
# Analyze (separate files so the full-scan results are not overwritten):
#   python analysis/scaling.py strong strong_ring_JOBID.out \
#       --csv results/strong_scaling_ring.csv --outdir figures/ring

GRID=4096
AGENTS=32768
ROUNDS=150
REPS=3
RANKS="1 2 4 8 16 32 64"

source env.sh
export PYTHONPATH=.

echo "job started $(date) on $(hostname)  python=$(command -v python)"
echo "strong ring: grid=$GRID agents=$AGENTS rounds=$ROUNDS reps=$REPS ranks=[$RANKS]"

# reps outermost so slow periods on the node are spread across all P and K
for REP in $(seq 1 $REPS); do
  for P in $RANKS; do
    for K in "" "--K 20" "--K 5" "--K 1"; do
      echo "rep=$REP P=$P K=[$K] $(date +%T)"
      srun -n $P --cpu-bind=cores python -m mpi_search.run_gridworld_mpi \
        --policy ring --grid $GRID --agents $AGENTS --seed 0 \
        --max-rounds $ROUNDS --fixed-rounds --timing $K
    done
  done
done

echo "job finished $(date)"
