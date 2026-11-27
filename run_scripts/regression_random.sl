#!/bin/bash
#SBATCH --account=anakano_429
#SBATCH --partition=epyc-64
#SBATCH --constraint=epyc-7513
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=regression_random_%j.out

source env.sh
export PYTHONPATH=.

OUT=regression_random_out
mkdir -p $OUT

python tests/test_serial_reference.py --grid 16 --agents 8 --seeds 5 --max-rounds 1000 \
  | sort > $OUT/serial.jsonl
echo "serial lines: $(wc -l < $OUT/serial.jsonl)"

for P in 1 2 3 5 8; do
  : > $OUT/mpi_$P.raw
  for S in 0 1 2 3 4; do
    for K in "" "--K 1" "--K 5" "--K 20"; do
      srun -n $P python -m mpi_search.run_gridworld_mpi \
        --grid 16 --agents 8 --seed $S --max-rounds 1000 $K >> $OUT/mpi_$P.raw
    done
  done
  sort $OUT/mpi_$P.raw > $OUT/mpi_$P.jsonl
  if diff -q $OUT/serial.jsonl $OUT/mpi_$P.jsonl > /dev/null; then
    echo "P=$P: PASS (identical to serial)"
  else
    echo "P=$P: FAIL"
    diff $OUT/serial.jsonl $OUT/mpi_$P.jsonl | head -10
  fi
done

# Expanding-search policy under MPI must match the full-scan serial reference.
for P in 1 3 8; do
  : > $OUT/ring_$P.raw
  for S in 0 1 2 3 4; do
    for K in "" "--K 1" "--K 5" "--K 20"; do
      srun -n $P python -m mpi_search.run_gridworld_mpi --policy ring \
        --grid 16 --agents 8 --seed $S --max-rounds 1000 $K >> $OUT/ring_$P.raw
    done
  done
  sort $OUT/ring_$P.raw > $OUT/ring_$P.jsonl
  if diff -q $OUT/serial.jsonl $OUT/ring_$P.jsonl > /dev/null; then
    echo "ring P=$P: PASS (identical to serial)"
  else
    echo "ring P=$P: FAIL"
    diff $OUT/serial.jsonl $OUT/ring_$P.jsonl | head -10
  fi
done
