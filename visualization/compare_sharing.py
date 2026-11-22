#!/usr/bin/env python3

from pathlib import Path
import argparse
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from env.gridworld import GridWorld
from agents.scripted_policy import choose_action


def run_condition(grid_size, num_agents, seed, rounds, sync_interval):
    """Run one deterministic serial simulation for visualization."""
    env = GridWorld(grid_size=grid_size, num_agents=num_agents)
    env.reset(seed=seed)

    shared_visited = set()
    trajectories = {
        agent.agent_id: [agent.position]
        for agent in env.agents
    }

    visit_counter = Counter()
    for agent in env.agents:
        visit_counter[agent.position] += 1

    first_goal_round = None
    first_goal_agent = None

    for round_num in range(1, rounds + 1):
        if (
            sync_interval is not None
            and (round_num - 1) % sync_interval == 0
        ):
            for agent in env.agents:
                updates = agent.get_new_observations()
                for x, y, timestep, result in updates:
                    shared_visited.add((x, y))

        shared_snapshot = frozenset(shared_visited)

        actions = {}
        for agent in env.agents:
            actions[agent.agent_id] = choose_action(
                agent,
                env.grid_size,
                shared_visited=shared_snapshot,
                seed=seed,
                round_num=round_num,
            )

        found_agents = env.apply_actions(
            actions=actions,
            timestep=round_num,
        )

        for agent in env.agents:
            trajectories[agent.agent_id].append(agent.position)
            visit_counter[agent.position] += 1

        if found_agents and first_goal_round is None:
            first_goal_round = round_num
            first_goal_agent = min(found_agents)

    unique_cells = len(visit_counter)
    duplicate_visits = sum(
        max(0, count - 1)
        for count in visit_counter.values()
    )
    total_visits = sum(visit_counter.values())
    redundancy = (
        duplicate_visits / total_visits
        if total_visits > 0
        else 0.0
    )

    return {
        "env": env,
        "trajectories": trajectories,
        "visit_counter": visit_counter,
        "goal_round": first_goal_round,
        "goal_agent": first_goal_agent,
        "unique_cells": unique_cells,
        "duplicate_visits": duplicate_visits,
        "redundancy": redundancy,
    }


def plot_condition(ax, result, title, grid_size):
    trajectories = result["trajectories"]
    visit_counter = result["visit_counter"]
    env = result["env"]

    heat = np.zeros((grid_size, grid_size), dtype=float)
    for (x, y), count in visit_counter.items():
        heat[y, x] = count

    ax.imshow(
        heat,
        origin="lower",
        interpolation="nearest",
        aspect="equal",
    )

    for agent_id, path in trajectories.items():
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]

        ax.plot(xs, ys, linewidth=1.0, alpha=0.7)
        ax.scatter(xs[0], ys[0], marker="o", s=30)
        ax.scatter(xs[-1], ys[-1], marker="x", s=35)

    gx, gy = env.goal_position
    ax.scatter(
        gx,
        gy,
        marker="*",
        s=150,
        edgecolors="black",
        linewidths=0.8,
    )

    goal_text = (
        f"goal round={result['goal_round']}"
        if result["goal_round"] is not None
        else "goal not reached"
    )

    ax.set_title(
        f"{title}\n"
        f"{goal_text}, "
        f"redundancy={result['redundancy']:.1%}"
    )

    ax.set_xlim(-0.5, grid_size - 0.5)
    ax.set_ylim(-0.5, grid_size - 0.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    if grid_size <= 32:
        ax.set_xticks(np.arange(0, grid_size, 1))
        ax.set_yticks(np.arange(0, grid_size, 1))
        ax.grid(which="major", linewidth=0.25, alpha=0.25)
    else:
        step = max(1, grid_size // 8)
        ax.set_xticks(np.arange(0, grid_size, step))
        ax.set_yticks(np.arange(0, grid_size, step))


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare multi-agent exploration with no sharing "
            "against sharing every round."
        )
    )
    parser.add_argument("--grid", type=int, default=64)
    parser.add_argument("--agents", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument(
        "--output",
        type=str,
        default="figures/exploration_no_sharing_vs_k1.png",
    )
    args = parser.parse_args()

    no_sharing = run_condition(
        grid_size=args.grid,
        num_agents=args.agents,
        seed=args.seed,
        rounds=args.rounds,
        sync_interval=None,
    )

    k1 = run_condition(
        grid_size=args.grid,
        num_agents=args.agents,
        seed=args.seed,
        rounds=args.rounds,
        sync_interval=1,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 6),
        constrained_layout=True,
    )

    plot_condition(axes[0], no_sharing, "No sharing", args.grid)
    plot_condition(axes[1], k1, "Share every round (K=1)", args.grid)

    fig.suptitle(
        (
            f"Multi-agent GridWorld exploration "
            f"(grid={args.grid}×{args.grid}, "
            f"agents={args.agents}, "
            f"seed={args.seed}, "
            f"rounds={args.rounds})"
        ),
        fontsize=14,
    )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figure to: {output_path}")

    print("\nNo sharing:")
    print(f"  goal round: {no_sharing['goal_round']}")
    print(f"  unique cells: {no_sharing['unique_cells']}")
    print(f"  duplicate visits: {no_sharing['duplicate_visits']}")
    print(f"  redundancy: {no_sharing['redundancy']:.3f}")

    print("\nK=1:")
    print(f"  goal round: {k1['goal_round']}")
    print(f"  unique cells: {k1['unique_cells']}")
    print(f"  duplicate visits: {k1['duplicate_visits']}")
    print(f"  redundancy: {k1['redundancy']:.3f}")


if __name__ == "__main__":
    main()
