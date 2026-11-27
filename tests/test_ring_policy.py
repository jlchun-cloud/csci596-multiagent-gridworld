"""Check that the expanding-search policy makes exactly the same moves as the
full-grid scan, with and without sharing, including grids that get fully
explored (where both must return None).

    PYTHONPATH=. python tests/test_ring_policy.py
"""

from agents import ring_policy, scripted_policy
from env.gridworld import GridWorld

# (grid, agents, rounds): the small grids are explored completely
CASES = [(6, 3, 60), (8, 4, 80), (16, 8, 150), (24, 5, 200), (32, 8, 200)]
SEEDS = range(5)
KS = [None, 20, 5, 1]


def run(policy, grid, n_agents, rounds, K, seed):
    """Serial run; returns every round's actions."""
    world = GridWorld(grid_size=grid, num_agents=n_agents)
    world.reset(seed=seed)
    shared = set()

    def sync():
        for a in world.agents:
            for (x, y, _, _) in a.get_new_observations():
                shared.add((x, y))

    if K is not None:
        sync()
    history = []
    for r in range(1, rounds + 1):
        actions = {a.agent_id: policy(a, grid, shared, seed=seed, round_num=r)
                   for a in world.agents}
        world.apply_actions(actions, timestep=r)
        history.append(actions)
        if K is not None and r % K == 0:
            sync()
    return history


def main():
    failures = 0
    total = 0
    for grid, n_agents, rounds in CASES:
        for K in KS:
            for seed in SEEDS:
                total += 1
                a = run(scripted_policy.choose_action, grid, n_agents, rounds, K, seed)
                b = run(ring_policy.choose_action, grid, n_agents, rounds, K, seed)
                if a != b:
                    failures += 1
                    first = next(i for i in range(rounds) if a[i] != b[i])
                    print(f"FAIL grid={grid} agents={n_agents} K={K} seed={seed} "
                          f"first difference at round {first + 1}")
    if failures:
        raise SystemExit(f"{failures}/{total} runs differ")
    print(f"PASS: ring policy identical to full scan in {total} runs")


if __name__ == "__main__":
    main()
