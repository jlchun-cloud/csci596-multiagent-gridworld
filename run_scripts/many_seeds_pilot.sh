#!/bin/bash

#SBATCH --account=anakano_429
#SBATCH --partition=epyc-64
#SBATCH --constraint=epyc-7513
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=manyseed_pilot_%j.out

source env.sh

export PYTHONPATH=.

for SEED in $(seq 0 9); do
    for K in "" "--K 20" "--K 5" "--K 1"; do

        echo "SEED=$SEED K=[$K]"

        srun -n 1 python -m mpi_search.run_gridworld_mpi \
            --grid 64 \
            --agents 8 \
            --seed $SEED \
            --max-rounds 10000 \
            $K

    done
done
