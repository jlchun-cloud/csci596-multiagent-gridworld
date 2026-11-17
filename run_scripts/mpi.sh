#!/bin/bash
#SBATCH --account=anakano_429
#SBATCH --partition=epyc-64
#SBATCH --constraint=epyc-7513
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=regression_fixed_%j.out

source env.sh
export PYTHONPATH=.

for K in "" "--K 20" "--K 5" "--K 1"; do
  for P in 1 2 4 8; do
    echo "P=$P K=[$K]"
    srun -n $P python -m mpi_search.run_gridworld_mpi \
      --fixed-layout --seed 42 --max-rounds 100 $K
  done
done