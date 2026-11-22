#!/bin/bash
#SBATCH --account=anakano_429
#SBATCH --partition=epyc-64
#SBATCH --constraint=epyc-7513
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=regression_fixed_rounds_%j.out

# Rank-invariance check for --fixed-rounds (the mode used by scaling runs).
# There is no serial reference for this mode, so every P is compared to P=1.
# Output has no timing fields, so it must be byte-identical across P.

source env.sh
export PYTHONPATH=.

OUT=regression_fixed_rounds_out
mkdir -p $OUT
echo "job started $(date)  python=$(command -v python)"

for P in 1 2 3 5 8; do
  : > $OUT/mpi_$P.raw
  for S in 0 1 2; do
    for K in "" "--K 1" "--K 5" "--K 20"; do
      srun -n $P python -m mpi_search.run_gridworld_mpi \
        --grid 32 --agents 16 --seed $S --max-rounds 200 --fixed-rounds $K \
        >> $OUT/mpi_$P.raw
    done
  done
  sort $OUT/mpi_$P.raw > $OUT/mpi_$P.jsonl

  if [ $P -eq 1 ]; then
    echo "P=1: $(wc -l < $OUT/mpi_1.jsonl) lines (expect 12) - reference"
  elif diff -q $OUT/mpi_1.jsonl $OUT/mpi_$P.jsonl > /dev/null; then
    echo "P=$P: PASS (identical to P=1)"
  else
    echo "P=$P: FAIL"
    diff $OUT/mpi_1.jsonl $OUT/mpi_$P.jsonl | head -10
  fi
done
echo "job finished $(date)"
