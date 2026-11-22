#!/bin/bash

module purge
module load gcc/13.3.0
module load openmpi/5.0.5

source ~/miniconda3/etc/profile.d/conda.sh
conda activate /project2/anakano_429/jlchun/conda_envs/csci596-gridworld

export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

export PYTHONPATH=/project2/anakano_429/jlchun/csci596-multiagent-grid:${PYTHONPATH:-}

cd /project2/anakano_429/jlchun/csci596-multiagent-grid
