"""Expanding-search version of agents.scripted_policy.choose_action.

Same decision as the full-grid scan: move one step toward a nearest
(Manhattan distance) unexplored cell, breaking ties with the same
(seed, agent_id, round) RNG. Instead of scanning every cell, it checks
the cells at distance 0, 1, 2, ... around the agent and stops at the first
distance that has an unexplored cell, so the cost per agent no longer grows
with the grid area.

The candidates at that distance are listed in the same order as the full
scan (y ascending, then x ascending), so the random tie-break picks the same
cell and the two policies produce identical moves
(tests/test_ring_policy.py checks this).
"""

import numpy as np


def choose_action(
    agent,
    grid_size,
    shared_visited=None,
    seed=0,
    round_num=0,
):
    x, y = agent.position
    visited = agent.visited
    shared = shared_visited if shared_visited is not None else ()

    # farthest cell from (x, y); beyond this every distance is empty
    max_distance = max(x, grid_size - 1 - x) + max(y, grid_size - 1 - y)

    candidates = []
    for d in range(max_distance + 1):
        for ty in range(max(0, y - d), min(grid_size - 1, y + d) + 1):
            w = d - abs(ty - y)
            for tx in ((x - w, x + w) if w else (x,)):
                if not 0 <= tx < grid_size:
                    continue
                target = (tx, ty)
                if target in visited or target in shared:
                    continue
                candidates.append(target)
        if candidates:
            break

    if not candidates:
        return None

    # same deterministic tie-break as agents.scripted_policy
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), int(agent.agent_id), int(round_num)])
    )
    target_x, target_y = candidates[int(rng.integers(0, len(candidates)))]

    # Move one step toward target (same priority as agents.scripted_policy).
    if target_x > x:
        return "right"
    if target_x < x:
        return "left"
    if target_y > y:
        return "up"
    if target_y < y:
        return "down"
    return None
