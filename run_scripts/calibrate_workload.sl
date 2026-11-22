#!/bin/bash
#SBATCH --account=anakano_429
#SBATCH --partition=epyc-64
#SBATCH --constraint=epyc-7513
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=calibrate_%j.out

# Single-rank timing for candidate scaling workloads.
# Each run is short (ROUNDS rounds); per-round cost is roughly constant because
# the policy scans the whole grid every round, so extrapolate:
#   est. P=1 time for R rounds  ~=  time_total_max / rounds_run * R
# Pick a workload whose P=1 time is ~1-3 min at the chosen R.

source env.sh
export PYTHONPATH=.

OUT=calibrate_out
mkdir -p $OUT
: > $OUT/calibrate.jsonl

ROUNDS=50
for G in 64 128 256; do
  for N in 64 128 256; do
    srun -n 1 python -m mpi_search.run_gridworld_mpi \
      --grid $G --agents $N --seed 0 --K 5 --max-rounds $ROUNDS \
      --fixed-rounds --timing | tee -a $OUT/calibrate.jsonl
  done
done

echo
echo "grid agents  sec/round  cells_explored/grid_cells"
python - <<'EOF'
import json
for line in open("calibrate_out/calibrate.jsonl"):
    d = json.loads(line)
    per = d["time_total_max"] / d["rounds_run"]
    cov = d["unique_cells"] / d["grid"] ** 2
    print(f'{d["grid"]:4d} {d["agents"]:6d}  {per:9.4f}  {cov:6.1%}')
EOF
