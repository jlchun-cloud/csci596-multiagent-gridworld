#!/bin/bash
#SBATCH --account=anakano_429
#SBATCH --partition=epyc-64
#SBATCH --constraint=epyc-7513
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=calibrate_ring_%j.out

# Single-rank timing of candidate workloads for --policy ring.
#
# The ring policy's cost per agent does not grow with the grid, so the
# workload is scaled up in agents. Agent density is held at the current
# scaling runs' 128 agents / 256x256 = 1 agent per 512 cells, which is also
# the density a weak-scaling run that grows the grid with P would keep.
#
# Every run is the full ROUNDS rounds, so no extrapolation is needed.
#
# Columns printed at the end:
#   compute/rnd  choosing and applying moves, per round
#   sync/rnd     whole sync per round (K=1). With every rank receiving every
#                agent's new cells, each rank pays about this merge cost at
#                ANY rank count, so it does not shrink as P grows.
#   pred_sync64  rough sync share of runtime at P=64:
#                sync / (compute/64 + sync), ignoring Allgatherv itself
#                and any load imbalance
#   rss_MB       peak memory of the single rank (each rank at P>1 holds
#                its own shared set and the final all-cells gather)
#
# Pick a size whose K=None P=1 time is ~1-3 min (strong scaling). For weak
# scaling choose agents/rank so that P=64 lands on one of these sizes.

source env.sh
export PYTHONPATH=.

OUT=calibrate_ring_out
mkdir -p $OUT
: > $OUT/calibrate_ring.jsonl

ROUNDS=150
# grid:agents pairs at 1 agent per 512 cells
SIZES="1024:2048 1448:4096 2048:8192 2896:16384 4096:32768 5792:65536"

# Runs the driver and then prints one {"maxrss_mb": ...} line for that run.
RUN='import runpy, sys, resource, json
sys.argv = ["run_gridworld_mpi"] + sys.argv[1:]
runpy.run_module("mpi_search.run_gridworld_mpi", run_name="__main__")
print(json.dumps({"maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}))'

echo "job started $(date) on $(hostname)"
for S in $SIZES; do
  G=${S%%:*}; N=${S##*:}
  for K in "" "--K 1"; do
    echo "grid=$G agents=$N K=[$K] $(date +%T)"
    srun -n 1 python -c "$RUN" --policy ring \
      --grid $G --agents $N --seed 0 --max-rounds $ROUNDS \
      --fixed-rounds --timing $K | tee -a $OUT/calibrate_ring.jsonl
  done
done

echo
python - "$OUT/calibrate_ring.jsonl" <<'EOF'
import json, sys
runs, last = [], None
for line in open(sys.argv[1]):
    d = json.loads(line)
    if "maxrss_mb" in d:
        if last is not None:
            last["rss"] = d["maxrss_mb"]
        continue
    last = d
    runs.append(d)

print(f'{"grid":>5} {"agents":>6} {"K":>4} {"total_s":>8} {"compute/rnd":>11} '
      f'{"sync/rnd":>9} {"pred_sync64":>11} {"coverage":>8} {"rss_MB":>7}')
for d in runs:
    r = d["rounds_run"]
    comp = d["time_compute_max"] / r
    sync = d["time_sync_max"] / r
    pred = f'{sync / (comp / 64 + sync):10.0%}' if d["K"] is not None else f'{"-":>10}'
    print(f'{d["grid"]:5d} {d["agents"]:6d} {str(d["K"]):>4} {d["time_total_max"]:8.1f} '
          f'{comp * 1e3:9.2f}ms {sync * 1e3:7.2f}ms {pred} '
          f'{d["unique_cells"] / d["grid"] ** 2:8.1%} {d.get("rss", float("nan")):7.0f}')
EOF
echo "job finished $(date)"
