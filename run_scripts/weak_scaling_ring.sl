#!/bin/bash
#SBATCH --account=anakano_429
#SBATCH --partition=epyc-64
#SBATCH --constraint=epyc-7513
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --output=weak_ring_%j.out

# Weak scaling with the expanding-search policy (--policy ring).
# Constant agents per rank AND constant agent density: the grid grows with P
# (side = sqrt(512 * agents)), like a fixed-density MD box. This works because
# the ring policy's cost per agent does not depend on grid size.
#   P=1: 512 agents on 512x512 ... P=64: 32768 agents on 4096x4096
# From calibrate_ring.sl: ~1.4 s compute per run at every P. Runs are short,
# so 5 reps.
#
# Every rank still receives every agent's new cells at each sync, so the
# per-rank sync cost grows with P; expect K=1 efficiency to fall with P.
#
# Analyze:
#   python analysis/scaling.py weak weak_ring_JOBID.out \
#       --csv results/weak_scaling_ring.csv --outdir figures/ring

AGENTS_PER_RANK=512
CELLS_PER_AGENT=512
ROUNDS=150
REPS=5
RANKS="1 2 4 8 16 32 64"

source env.sh
export PYTHONPATH=.

echo "job started $(date) on $(hostname)  python=$(command -v python)"
echo "weak ring: agents/rank=$AGENTS_PER_RANK cells/agent=$CELLS_PER_AGENT rounds=$ROUNDS reps=$REPS ranks=[$RANKS]"

for REP in $(seq 1 $REPS); do
  for P in $RANKS; do
    AGENTS=$((AGENTS_PER_RANK * P))
    GRID=$(python -c "print(round(($AGENTS * $CELLS_PER_AGENT) ** 0.5))")
    for K in "" "--K 20" "--K 5" "--K 1"; do
      echo "rep=$REP P=$P agents=$AGENTS grid=$GRID K=[$K] $(date +%T)"
      srun -n $P --cpu-bind=cores python -m mpi_search.run_gridworld_mpi \
        --policy ring --grid $GRID --agents $AGENTS --seed 0 \
        --max-rounds $ROUNDS --fixed-rounds --timing $K
    done
  done
done

echo "job finished $(date)"
