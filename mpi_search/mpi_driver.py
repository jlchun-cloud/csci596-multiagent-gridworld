import numpy as np
from mpi4py import MPI

OBS = np.dtype([("round", "i4"), ("agent", "i4"),
                ("x", "i4"), ("y", "i4"), ("found", "i1")])
CELL = np.dtype([("agent", "i4"), ("x", "i4"), ("y", "i4")])
NONE_ID = 2**31 - 1          # "no agent" marker for the MIN reductions


def my_agent_ids(rank, size, n_agents):
    """Block distribution of agent IDs over ranks."""
    return range(rank * n_agents // size, (rank + 1) * n_agents // size)


def allgatherv_records(comm, local):
    """Concatenate structured arrays from all ranks (any length, even 0), in rank order."""
    size = comm.Get_size()
    local = np.ascontiguousarray(local)
    counts = np.empty(size, dtype="i")
    comm.Allgather(np.array([local.nbytes], dtype="i"), counts)
    displs = np.zeros(size, dtype="i")
    displs[1:] = np.cumsum(counts)[:-1]
    raw = np.empty(int(counts.sum()), dtype=np.uint8)
    comm.Allgatherv(local.view(np.uint8), [raw, counts, displs, MPI.BYTE])
    return raw.view(local.dtype)


def pack_new_observations(agents):
    rows = []
    for a in agents:
        for (x, y, t, f) in a.get_new_observations():
            rows.append((t, a.agent_id, x, y, f))
    return np.array(rows, dtype=OBS) if rows else np.empty(0, dtype=OBS)


def run_search(comm, world, choose_action, K, max_rounds):
    """
    `world` is a GridWorld whose .agents holds ONLY this rank's agents.

    Conventions (must match the serial code):
      - Round 0: agents have recorded their starting cells; goal check runs.
      - If K is not None: sync at round 0 and after every round t with
        t % K == 0, but only if the goal has not been found yet and t < max_rounds.
      - Each round t: all agents choose from the start-of-round state, then
        all move and record with timestamp t (world.apply_actions).
      - The goal check comes after the moves and BEFORE the sync.
      - Winner = lowest agent ID among agents that reach the goal in that round.
    """
    agents = world.agents
    goal = world.goal_position
    seed = world.seed
    grid_size = world.grid_size

    shared = set()                  # cells learned from other ranks via sync
    sync_events = 0
    updates_sent = 0
    sync_time = 0.0
    winner = None

    def do_sync():
        nonlocal sync_events, updates_sent, sync_time
        t0 = MPI.Wtime()
        allobs = allgatherv_records(comm, pack_new_observations(agents))
        for x, y in zip(allobs["x"], allobs["y"]):
            shared.add((int(x), int(y)))
        sync_events += 1
        updates_sent += len(allobs)
        sync_time += MPI.Wtime() - t0

    # ---- round 0 goal check ----
    local_min = min((a.agent_id for a in agents if a.position == goal),
                    default=NONE_ID)
    best = comm.allreduce(local_min, op=MPI.MIN)
    found_round = 0 if best != NONE_ID else None
    if found_round == 0:
        winner = best

    comm.Barrier()
    t_begin = MPI.Wtime()

    # ---- round-0 sync ----
    if found_round is None and K is not None:
        do_sync()

    # ---- main loop ----
    r = 0
    while found_round is None and r < max_rounds:
        r += 1

        # phase 1: every agent chooses from the start-of-round state
        actions = {
            a.agent_id: choose_action(a, grid_size, shared,
                                      seed=seed, round_num=r)
            for a in agents
        }

        # phase 2: everyone moves and records (same timestep for all)
        found_agents = world.apply_actions(actions, timestep=r)

        # goal check first, so no sync happens in the round the goal is found
        local_min = min(found_agents, default=NONE_ID)
        best = comm.allreduce(local_min, op=MPI.MIN)
        if best != NONE_ID:
            found_round = r
            winner = best
            break

        # no sync after the final allowed round (matches the serial code)
        if K is not None and r % K == 0 and r < max_rounds:
            do_sync()

    comm.Barrier()
    total_time = MPI.Wtime() - t_begin

    # ---- final metrics: gather every agent's visited cells ----
    rows = [(a.agent_id, x, y) for a in agents for (x, y) in a.visited]
    local = np.array(rows, dtype=CELL) if rows else np.empty(0, dtype=CELL)
    allc = allgatherv_records(comm, local)
    per_agent_sum = len(allc)
    team_unique = len({(int(x), int(y)) for x, y in zip(allc["x"], allc["y"])})
    duplicates = per_agent_sum - team_unique

    return {
        "ranks": comm.Get_size(),
        "K": K,
        "goal_found": found_round is not None,
        "goal_round": found_round,
        "winner": winner,
        "total_agent_cells": per_agent_sum,
        "unique_cells": team_unique,
        "duplicate_exploration": duplicates,
        "redundancy": duplicates / per_agent_sum if per_agent_sum else 0.0,
        "sync_events": sync_events,
        "updates_sent": updates_sent,
        "time_total_max": comm.reduce(total_time, op=MPI.MAX, root=0),
        "time_sync_max": comm.reduce(sync_time, op=MPI.MAX, root=0),
    }