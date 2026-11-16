def choose_action(
    agent,
    grid_size,
    shared_visited=None,
    seed=0,
    round_num=0,
):
    import numpy as np

    x, y = agent.position

    known_visited = set(
        agent.visited.keys()
    )

    if shared_visited is not None:
        known_visited.update(
            shared_visited
        )

    # Find nearest unexplored cells.
    min_distance = None
    candidates = []

    for target_y in range(grid_size):

        for target_x in range(grid_size):

            target = (
                target_x,
                target_y,
            )

            if target in known_visited:
                continue

            distance = (
                abs(target_x - x)
                + abs(target_y - y)
            )

            if (
                min_distance is None
                or distance < min_distance
            ):
                min_distance = distance
                candidates = [target]

            elif distance == min_distance:
                candidates.append(target)

    if not candidates:
        return None

    # Deterministic random tie-breaking.
    #
    # Same:
    #   seed
    #   agent_id
    #   round
    #
    # => same choice on every MPI rank.
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [
                int(seed),
                int(agent.agent_id),
                int(round_num),
            ]
        )
    )

    target_index = int(
        rng.integers(
            0,
            len(candidates),
        )
    )

    target_x, target_y = (
        candidates[target_index]
    )

    # Move one step toward target.
    if target_x > x:
        return "right"

    if target_x < x:
        return "left"

    if target_y > y:
        return "up"

    if target_y < y:
        return "down"

    return None
