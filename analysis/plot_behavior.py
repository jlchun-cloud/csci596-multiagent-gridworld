#!/usr/bin/env python3
"""Create simple behavioral plots from a summary CSV."""

import argparse
import csv
import os
import matplotlib.pyplot as plt


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("summary_csv")
    p.add_argument("--outdir", default="figures")
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    rows = load(args.summary_csv)
    labels = [r["sharing"] for r in rows]
    redund = [100 * float(r["mean_redundancy"]) for r in rows]
    rounds = [float(r["mean_goal_round"]) for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(labels, redund)
    ax.set_xlabel("Sharing interval")
    ax.set_ylabel("Mean redundancy (%)")
    ax.set_title("Redundant exploration vs. sharing interval")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "redundancy_vs_sharing.png"), dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(labels, rounds)
    ax.set_xlabel("Sharing interval")
    ax.set_ylabel("Mean goal round")
    ax.set_title("Goal-finding time vs. sharing interval")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "goal_round_vs_sharing.png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
