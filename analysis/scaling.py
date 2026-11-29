#!/usr/bin/env python3
"""Summarize and plot MPI strong/weak scaling runs.

Input: one or more files containing JSON lines printed by
    python -m mpi_search.run_gridworld_mpi ... --fixed-rounds --timing
(Slurm .out files are fine; non-JSON lines are ignored.)

Repeated runs of the same (K, ranks) are reduced with the median.

Strong scaling (fixed problem, vary P):
    speedup    S(P) = T(P0) * P0 / T(P)      (P0 = smallest rank count, usually 1)
    efficiency E(P) = S(P) / P
Weak scaling (fixed work per rank, vary P):
    efficiency E(P) = T(P0) / T(P)

Time fractions (each is a max over ranks, so they need not sum to 1):
    comm_frac  = (time_sync_max - time_wait_max) / time_total_max
    wait_frac  = time_wait_max / time_total_max
Without sharing (K=None) there is no sync barrier, so wait is not measured:
wait_frac is left empty and those runs are not drawn in the wait plot.

Examples:
    python analysis/scaling.py strong strong_*.out \
        --csv results/strong_scaling.csv --outdir figures
    python analysis/scaling.py weak weak_*.out \
        --csv results/weak_scaling.csv --outdir figures
"""

import argparse
import csv
import json
import os
import statistics
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Categorical slots 1-4 (light mode) from the dataviz reference palette,
# assigned in fixed order to the sharing settings so colors never shift.
SERIES_ORDER = [None, 20, 5, 1]
SERIES_COLOR = {None: "#2a78d6", 20: "#eb6834", 5: "#1baf7a", 1: "#eda100"}
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
IDEAL = "#8a8985"


def sharing_label(k):
    return "No sharing" if k is None else f"K={k}"


def load(paths):
    runs = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "time_total_max" not in d:
                    continue          # behavioral-only line (no --timing)
                runs.append(d)
    return runs


def filter_runs(runs, args):
    out = []
    for d in runs:
        if args.grid is not None and d["grid"] != args.grid:
            continue
        if args.agents is not None and d["agents"] != args.agents:
            continue
        if args.rounds is not None and d["rounds_run"] != args.rounds:
            continue
        if args.policy is not None and d.get("policy", "scan") != args.policy:
            continue
        out.append(d)
    return out


def check_config(runs, mode):
    """Refuse to mix different experiments in one summary."""
    if not all(d.get("fixed_rounds") for d in runs):
        sys.exit("error: some runs were not --fixed-rounds; timings are not comparable")
    # runs from before --policy existed have no field and used the full scan
    policies = {d.get("policy", "scan") for d in runs}
    if len(policies) > 1:
        sys.exit(f"error: several policies mixed: {sorted(policies)}\n"
                 "       use --policy to select one")
    if mode == "strong":
        configs = {(d["grid"], d["agents"], d["rounds_run"]) for d in runs}
        if len(configs) > 1:
            sys.exit(f"error: several strong-scaling problems mixed: {sorted(configs)}\n"
                     "       use --grid/--agents/--rounds to select one")
    else:
        per_rank = {d["agents"] / d["ranks"] for d in runs}
        rounds = {d["rounds_run"] for d in runs}
        if len(per_rank) > 1 or len(rounds) > 1:
            sys.exit(f"error: weak scaling needs constant agents/rank and rounds; "
                     f"got agents/rank={sorted(per_rank)}, rounds={sorted(rounds)}")


def med(values):
    return statistics.median(values) if values else None


def summarize(runs, mode):
    groups = defaultdict(list)
    for d in runs:
        groups[(d["K"], d["ranks"])].append(d)

    rows = []
    for (k, p), ds in groups.items():
        total = [d["time_total_max"] for d in ds]
        sync = med([d["time_sync_max"] for d in ds])
        # Without sharing there is no sync and so no timed barrier: imbalance
        # wait is not measured (it is not zero). Leave it empty.
        wait = med([d["time_wait_max"] for d in ds]) if k is not None else None
        t = med(total)
        rows.append({
            "mode": mode,
            "K": k,
            "sharing": sharing_label(k),
            "policy": ds[0].get("policy", "scan"),
            "grid": ds[0]["grid"],
            "agents": ds[0]["agents"],
            "rounds": ds[0]["rounds_run"],
            "ranks": p,
            "n_reps": len(ds),
            "time_total_median": t,
            "time_total_min": min(total),
            "time_total_max": max(total),
            "time_compute_max": med([d["time_compute_max"] for d in ds]),
            "time_compute_mean": med([d["time_compute_mean"] for d in ds]),
            "time_sync": sync,
            "time_wait": wait,
            "time_comm": sync - (wait or 0.0),
            "time_goalcheck": med([d["time_goalcheck_max"] for d in ds]),
            "comm_frac": (sync - (wait or 0.0)) / t if t else None,
            "wait_frac": wait / t if (t and wait is not None) else None,
            "load_imbalance": med([d["load_imbalance"] for d in ds
                                   if d["load_imbalance"] is not None]),
        })

    # speedup / efficiency against the smallest rank count of the same K
    by_k = defaultdict(list)
    for r in rows:
        by_k[r["K"]].append(r)
    for rs in by_k.values():
        rs.sort(key=lambda r: r["ranks"])
        base = rs[0]
        for r in rs:
            r["baseline_ranks"] = base["ranks"]
            if mode == "strong":
                r["speedup"] = base["time_total_median"] * base["ranks"] / r["time_total_median"]
                r["efficiency"] = r["speedup"] / r["ranks"]
            else:
                r["speedup"] = None
                r["efficiency"] = base["time_total_median"] / r["time_total_median"]

    rows.sort(key=lambda r: (SERIES_ORDER.index(r["K"]) if r["K"] in SERIES_ORDER else 99,
                             r["ranks"]))
    return rows


FIELDS = ["mode", "K", "sharing", "grid", "agents", "rounds", "ranks", "n_reps",
          "time_total_median", "time_total_min", "time_total_max",
          "time_compute_max", "time_compute_mean", "time_sync", "time_wait",
          "time_comm", "time_goalcheck", "comm_frac", "wait_frac",
          "load_imbalance", "baseline_ranks", "speedup", "efficiency", "policy"]


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in FIELDS})


# ---------------------------------------------------------------- plotting

def style(ax, ylabel, ranks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ranks)
    ax.set_xticklabels([str(p) for p in ranks])
    ax.minorticks_off()
    ax.set_xlabel("MPI ranks (P)", color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)


def series(rows):
    by_k = defaultdict(list)
    for r in rows:
        by_k[r["K"]].append(r)
    order = [k for k in SERIES_ORDER if k in by_k] + \
            [k for k in by_k if k not in SERIES_ORDER]
    return [(k, sorted(by_k[k], key=lambda r: r["ranks"])) for k in order]


def end_labels(fig, ax, ends, min_gap_px=26):
    """Direct-label line ends, but only if every label fits beside its own
    point. When lines end close together the legend alone carries identity,
    because shifted labels would point at the wrong line."""
    fig.canvas.draw()
    to_px = ax.transData.transform
    ys = sorted(to_px((x, y))[1] for _, x, y in ends)
    if any(b - a < min_gap_px for a, b in zip(ys, ys[1:])):
        return
    for text, x, y in ends:
        ax.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK_2)


def line_plot(rows, field, ylabel, title, subtitle, path, ranks, ideal=None,
              ylim=None, percent=False, logy=False):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    if ideal is not None:
        ax.plot(ranks, [ideal(p) for p in ranks], linestyle=(0, (4, 3)),
                color=IDEAL, linewidth=1.5, label="Ideal", zorder=1)
    ends = []
    for k, rs in series(rows):
        xs = [r["ranks"] for r in rs]
        ys = [r[field] * (100 if percent else 1) for r in rs]
        color = SERIES_COLOR.get(k, INK_2)
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5,
                label=sharing_label(k), zorder=3)
        ends.append((sharing_label(k), xs[-1], ys[-1]))
    style(ax, ylabel, ranks)
    if logy:
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}"))
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(ranks[0] / 1.25, ranks[-1] * 1.7)   # room for end labels
    fig.suptitle(title, color=INK, x=0.02, ha="left", fontsize=12, y=0.97)
    ax.set_title(subtitle, color=INK_2, loc="left", fontsize=9, pad=8)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="best")
    fig.tight_layout()
    end_labels(fig, ax, ends)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"wrote {path}")


def plot(rows, mode, outdir):
    os.makedirs(outdir, exist_ok=True)
    ranks = sorted({r["ranks"] for r in rows})
    r0 = rows[0]
    if mode == "strong":
        desc = f'{r0["grid"]}×{r0["grid"]} grid, {r0["agents"]} agents, {r0["rounds"]} rounds'
    else:
        desc = f'{r0["agents"] // r0["ranks"]} agents/rank, {r0["rounds"]} rounds'
    if r0["policy"] != "scan":
        desc += f', {r0["policy"]} policy'

    M = mode.capitalize()
    strong = mode == "strong"
    if strong:
        p0 = ranks[0]
        t0 = statistics.median(r["time_total_median"] for r in rows
                               if r["ranks"] == p0)
    line_plot(rows, "time_total_median", "Time (s)",
              f"{M} scaling: runtime", desc,
              os.path.join(outdir, f"{mode}_runtime.png"), ranks,
              ideal=(lambda p: t0 * p0 / p) if strong else None,
              logy=strong, ylim=None if strong else (0, None))
    if strong:
        line_plot(rows, "speedup", "Speedup",
                  "Strong scaling: speedup", desc,
                  os.path.join(outdir, "strong_speedup.png"), ranks,
                  ideal=lambda p: p, logy=True)
    line_plot(rows, "efficiency", "Parallel efficiency (%)",
              f"{M} scaling: parallel efficiency", desc,
              os.path.join(outdir, f"{mode}_efficiency.png"), ranks,
              ideal=lambda p: 100, ylim=(0, 115), percent=True)
    shared = [r for r in rows if r["K"] is not None]
    if shared:
        line_plot(shared, "comm_frac", "Communication (% of runtime)",
                  f"{M} scaling: communication share", desc,
                  os.path.join(outdir, f"{mode}_comm_fraction.png"), ranks,
                  ylim=(0, None), percent=True)
    # No-sharing runs have no barrier, so their wait is not measured; plotting
    # them at 0 would read as "no imbalance".
    if shared:
        line_plot(shared, "wait_frac", "Waiting for slower ranks (% of runtime)",
                  f"{M} scaling: load-imbalance wait",
                  desc + " · no-sharing runs have no barrier, so wait is not measured",
                  os.path.join(outdir, f"{mode}_wait_fraction.png"), ranks,
                  ylim=(0, None), percent=True)


def print_table(rows, mode):
    head = f'{"sharing":>10} {"P":>4} {"n":>3} {"time(s)":>9} ' + \
           (f'{"speedup":>8} ' if mode == "strong" else "") + \
           f'{"eff":>6} {"comm%":>6} {"wait%":>6} {"imbal":>6}'
    print(head)
    for r in rows:
        line = f'{r["sharing"]:>10} {r["ranks"]:>4} {r["n_reps"]:>3} {r["time_total_median"]:>9.3f} '
        if mode == "strong":
            line += f'{r["speedup"]:>8.2f} '
        wait = f'{100 * r["wait_frac"]:>5.1f}%' if r["wait_frac"] is not None else f'{"-":>6}'
        line += (f'{100 * r["efficiency"]:>5.1f}% {100 * r["comm_frac"]:>5.1f}% '
                 f'{wait} {r["load_imbalance"] or 0:>6.3f}')
        print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=["strong", "weak"])
    p.add_argument("inputs", nargs="+", help="files with --timing JSON lines")
    p.add_argument("--csv", help="write the summary table here")
    p.add_argument("--outdir", default="figures", help="where to write PNGs")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--grid", type=int, help="keep only this grid size")
    p.add_argument("--agents", type=int, help="keep only this agent count")
    p.add_argument("--rounds", type=int, help="keep only this round count")
    p.add_argument("--policy", choices=["scan", "ring"],
                   help="keep only this policy (runs without the field count as scan)")
    args = p.parse_args()

    runs = filter_runs(load(args.inputs), args)
    if not runs:
        sys.exit("error: no --timing JSON lines found")
    check_config(runs, args.mode)
    rows = summarize(runs, args.mode)

    print_table(rows, args.mode)
    if args.csv:
        write_csv(rows, args.csv)
        print(f"wrote {args.csv}")
    if not args.no_plots:
        plot(rows, args.mode, args.outdir)


if __name__ == "__main__":
    main()
