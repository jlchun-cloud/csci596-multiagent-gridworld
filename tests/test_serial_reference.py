import argparse
import json

from agents.scripted_policy import choose_action
from env.gridworld import GridWorld


def run(grid, n_agents, seed, K, max_rounds):
    env = GridWorld(grid_size=grid, num_agents=n_agents)
    env.reset(seed=seed)

    shared = set()
    syncs = 0
    updates = 0
    goal_round = None
    winner = None

    # round-0 goal check (not in her test file; the MPI driver has it)
    at_goal = [a.agent_id for a in env.agents
               if a.position == env.goal_position]
    if at_goal:
        goal_round, winner = 0, min(at_goal)

    r = 0
    while goal_round is None and r < max_rounds:
        r += 1

        # sync at start of round r  ==  after round r-1 when (r-1) % K == 0
        if K is not None and (r - 1) % K == 0:
            syncs += 1
            for a in env.agents:
                new = a.get_new_observations()
                updates += len(new)
                for (x, y, t, f) in new:
                    shared.add((x, y))

        snapshot = frozenset(shared)
        actions = {
            a.agent_id: choose_action(a, env.grid_size, shared_visited=snapshot,
                                      seed=seed, round_num=r)
            for a in env.agents
        }
        found = env.apply_actions(actions=actions, timestep=r)
        if found:
            goal_round, winner = r, min(found)

    cells = [c for a in env.agents for c in a.visited.keys()]
    total = len(cells)
    unique = len(set(cells))
    return {"seed": seed, "K": K,
            "goal_round": goal_round, "winner": winner,
            "total_agent_cells": total, "unique_cells": unique,
            "duplicate_exploration": total - unique,
            "sync_events": syncs, "updates_sent": updates}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--grid", type=int, default=16)
    p.add_argument("--agents", type=int, default=8)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--max-rounds", type=int, default=1000)
    args = p.parse_args()

    for seed in range(args.seeds):
        for K in (None, 1, 5, 20):
            print(json.dumps(run(args.grid, args.agents, seed, K, args.max_rounds)))
