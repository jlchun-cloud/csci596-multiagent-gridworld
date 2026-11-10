def choose_action(agent, grid_size, shared_visited=None):
    x, y = agent.position

    # Cells this agent already knows have been checked
    known_visited = set(agent.visited.keys())

    # Later, MPI/shared information can be added here
    if shared_visited is not None:
        known_visited = known_visited.union(shared_visited)

    # Find all cells that are still unknown
    unvisited = []

    for ty in range(grid_size):
        for tx in range(grid_size):
            if (tx, ty) not in known_visited:
                distance = abs(tx - x) + abs(ty - y)
                unvisited.append((distance, tx, ty))

    # Entire grid has been explored
    if not unvisited:
        return None

    # Choose nearest unexplored cell
    unvisited.sort()
    _, target_x, target_y = unvisited[0]

    # Move one step toward it
    if target_x > x:
        return "right"
    if target_x < x:
        return "left"
    if target_y > y:
        return "up"
    if target_y < y:
        return "down"

    return None
