import argparse
import json
from mpi4py import MPI

from agents import ring_policy, scripted_policy
from env.gridworld import GridWorld
from mpi_search.mpi_driver import run_search, my_agent_ids

POLICIES = {"scan": scripted_policy.choose_action,
            "ring": ring_policy.choose_action}

FIXED_GOAL = (5, 3)
FIXED_STARTS = [(0, 0), (7, 0), (0, 7), (7, 7)]


def make_rank_world(comm, grid, n_agents, seed, fixed_layout):
    """A GridWorld holding only this rank's agents, created by GridWorld.reset()."""
    world = GridWorld(grid_size=grid, num_agents=n_agents)
    ids = my_agent_ids(comm.Get_rank(), comm.Get_size(), n_agents)
    world.reset(seed=seed, agent_ids=ids)

    if fixed_layout:                  
        world.goal_position = FIXED_GOAL
        for a in world.agents:
            a.position = FIXED_STARTS[a.agent_id]
            a.visited = {}
            a.new_observations = []
            a.record_observation(position=a.position,
                                 timestep=0,
                                 found_goal=(a.position == world.goal_position))
    return world


p = argparse.ArgumentParser()
p.add_argument("--grid", type=int, default=8)
p.add_argument("--agents", type=int, default=4)
p.add_argument("--K", type=int, default=None)       # omit for no sharing
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max-rounds", type=int, default=100000)
p.add_argument("--fixed-layout", action="store_true")
p.add_argument("--fixed-rounds", action="store_true",
               help="ignore the goal; run exactly --max-rounds (scaling runs)")
p.add_argument("--timing", action="store_true",
               help="also print ranks, rounds and timing fields")
p.add_argument("--policy", choices=POLICIES, default="scan",
               help="scan: full-grid scan (agents.scripted_policy); "
                    "ring: expanding search, same moves, faster (agents.ring_policy)")
args = p.parse_args()

if args.fixed_layout:
    assert args.grid == 8 and args.agents == 4, "fixed layout is 8x8 with 4 agents"

comm = MPI.COMM_WORLD
world = make_rank_world(comm, args.grid, args.agents, args.seed, args.fixed_layout)
result = run_search(comm, world, POLICIES[args.policy], args.K, args.max_rounds,
                    fixed_rounds=args.fixed_rounds)

if comm.Get_rank() == 0:
    # default output is kept byte-identical for the serial/MPI regression diff
    keys = ["goal_round", "winner", "total_agent_cells", "unique_cells",
            "duplicate_exploration", "sync_events", "updates_sent"]
    out = {"seed": args.seed, "K": args.K, **{k: result[k] for k in keys}}
    if args.timing:
        out.update(policy=args.policy, grid=args.grid, agents=args.agents,
                   fixed_rounds=args.fixed_rounds,
                   **{k: result[k] for k in
                      ["ranks", "rounds_run", "time_total_max", "time_sync_max",
                       "time_wait_max", "time_goalcheck_max",
                       "time_compute_max", "time_compute_mean",
                       "time_compute_min", "load_imbalance"]})
    print(json.dumps(out))