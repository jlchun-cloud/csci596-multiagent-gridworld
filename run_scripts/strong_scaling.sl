#!/bin/bash
#SBATCH --account=anakano_429
#SBATCH --partition=epyc-64
#SBATCH --constraint=epyc-7513
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=02:30:00
#SBATCH --output=strong_%j.out

# Strong scaling: fixed problem, vary MPI ranks.
# Workload chosen from calibrate_workload.sl: ~0.82 s/round on one rank
# => ~2 min per P=1 run; grid stays ~25-30% explored at the end.
#
# Analyze:
#   python analysis/scaling.py strong strong_JOBID.out \
#       --csv results/strong_scaling.csv --outdir figures

GRID=256
AGENTS=128
ROUNDS=150
REPS=3
RANKS="1 2 4 8 16 32 64"

source env.sh
export PYTHONPATH=.

echo "job started $(date) on $(hostname)  python=$(command -v python)"
echo "strong: grid=$GRID agents=$AGENTS rounds=$ROUNDS reps=$REPS ranks=[$RANKS]"

# reps outermost so slow periods on the node are spread across all P and K
for REP in $(seq 1 $REPS); do
  for P in $RANKS; do
    for K in "" "--K 20" "--K 5" "--K 1"; do
      echo "rep=$REP P=$P K=[$K] $(date +%T)"
      srun -n $P --cpu-bind=cores python -m mpi_search.run_gridworld_mpi \
        --grid $GRID --agents $AGENTS --seed 0 --max-rounds $ROUNDS \
        --fixed-rounds --timing $K
    done
  done
done

echo "job finished $(date)"
