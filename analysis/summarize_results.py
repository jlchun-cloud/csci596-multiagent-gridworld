#!/usr/bin/env python3
"""Parse JSON lines from a Slurm output file and write CSV summaries.

Example:
    python analysis/summarize_results.py manyseed_pilot_12345.out \
        --raw-csv results/raw.csv \
        --summary-csv results/summary.csv
"""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict


def load_records(path):
    records = []
    seen = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue
            row = json.loads(line)
            key = (row.get("seed"), row.get("K"), row.get("ranks"))
            if key in seen:
                continue
            seen.add(key)
            row["redundancy"] = (
                row["duplicate_exploration"] / row["total_agent_cells"]
                if row.get("total_agent_cells") else 0.0
            )
            records.append(row)
    return records


def sharing_label(k):
    return "No sharing" if k is None else f"K={k}"


def write_raw(records, path):
    fields = [
        "seed", "K", "sharing", "goal_round", "winner",
        "total_agent_cells", "unique_cells", "duplicate_exploration",
        "redundancy", "sync_events", "updates_sent",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in records:
            out = {k: row.get(k) for k in fields}
            out["sharing"] = sharing_label(row.get("K"))
            w.writerow(out)


def mean(values):
    return sum(values) / len(values) if values else math.nan


def write_summary(records, path):
    groups = defaultdict(list)
    for row in records:
        groups[row.get("K")].append(row)

    order = [None, 20, 5, 1]
    fields = [
        "sharing", "trials", "mean_goal_round", "median_goal_round",
        "std_goal_round", "mean_redundancy", "mean_duplicate_exploration",
        "mean_unique_cells", "mean_sync_events", "mean_updates_sent",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k in order:
            rows = groups.get(k, [])
            if not rows:
                continue
            goals = [r["goal_round"] for r in rows if r.get("goal_round") is not None]
            out = {
                "sharing": sharing_label(k),
                "trials": len(rows),
                "mean_goal_round": mean(goals),
                "median_goal_round": statistics.median(goals),
                "std_goal_round": statistics.stdev(goals) if len(goals) > 1 else 0.0,
                "mean_redundancy": mean([r["redundancy"] for r in rows]),
                "mean_duplicate_exploration": mean([r["duplicate_exploration"] for r in rows]),
                "mean_unique_cells": mean([r["unique_cells"] for r in rows]),
                "mean_sync_events": mean([r["sync_events"] for r in rows]),
                "mean_updates_sent": mean([r["updates_sent"] for r in rows]),
            }
            w.writerow(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--raw-csv", default="results/behavioral_raw.csv")
    p.add_argument("--summary-csv", default="results/behavioral_summary.csv")
    args = p.parse_args()

    records = load_records(args.input)
    write_raw(records, args.raw_csv)
    write_summary(records, args.summary_csv)
    print(f"Parsed {len(records)} JSON records")
    print(f"Wrote {args.raw_csv}")
    print(f"Wrote {args.summary_csv}")


if __name__ == "__main__":
    main()
