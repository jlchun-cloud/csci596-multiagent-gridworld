import argparse
import json
from mpi4py import MPI

from agents.scripted_policy import choose_action
from env.gridworld import GridWorld
from mpi_search.mpi_driver import run_search, my_agent_ids

FIXED_GOAL = (5, 3)
FIXED_STARTS = [(0, 0), (7, 0), (0, 7), (7, 7)]


def make_rank_world(comm, grid, n_agents, seed, fixed_layout):
    """A GridWorld holding only this rank's agents, created by GridWorld.reset()."""
    world = GridWorld(grid_size=grid, num_agents=n_agents)
    ids = my_agent_ids(comm.Get_rank(), comm.Get_size(), n_agents)
    world.reset(seed=seed, agent_ids=ids)

    if fixed_layout:                       # same override her test applies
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
args = p.parse_args()

if args.fixed_layout:
    assert args.grid == 8 and args.agents == 4, "fixed layout is 8x8 with 4 agents"

comm = MPI.COMM_WORLD
world = make_rank_world(comm, args.grid, args.agents, args.seed, args.fixed_layout)
result = run_search(comm, world, choose_action, args.K, args.max_rounds)

if comm.Get_rank() == 0:
    keys = ["goal_round", "winner", "total_agent_cells", "unique_cells",
            "duplicate_exploration", "sync_events", "updates_sent"]
    print(json.dumps({"seed": args.seed, "K": args.K,
                      **{k: result[k] for k in keys}}))