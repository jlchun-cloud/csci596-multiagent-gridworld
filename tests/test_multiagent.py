from env.gridworld import GridWorld
from agents.scripted_policy import choose_action


env = GridWorld(
    grid_size=8,
    num_agents=4,
)

env.reset(seed=42)

# Use a fixed non-trivial goal for debugging
env.goal_position = (5, 3)

# Start agents in four corners
start_positions = [
    (0, 0),
    (7, 0),
    (0, 7),
    (7, 7),
]

for agent, position in zip(env.agents, start_positions):
    agent.position = position
    agent.visited = {}
    agent.new_observations = []

    agent.record_observation(
        position=position,
        timestep=0,
        found_goal=(position == env.goal_position),
    )

print("Hidden goal:", env.goal_position)

print("\nStarting positions:")
for agent in env.agents:
    print(f"Agent {agent.agent_id}: {agent.position}")

max_rounds = 100
goal_found = False

for round_num in range(1, max_rounds + 1):

    for agent in env.agents:

        action = choose_action(
            agent,
            env.grid_size,
        )

        if action is None:
            continue

        found = env.move_agent(
            agent_id=agent.agent_id,
            action=action,
        )

        if found:
            print(
                f"\nGOAL FOUND by Agent {agent.agent_id}"
            )
            print("Position:", agent.position)
            print("Simulation round:", round_num)

            goal_found = True
            break

    if goal_found:
        break

if not goal_found:
    print("\nGoal not found.")

# ---------------------------------
# Exploration statistics
# ---------------------------------

all_agent_cells = []

for agent in env.agents:
    all_agent_cells.extend(agent.visited.keys())

unique_global_cells = set(all_agent_cells)

total_agent_cells = len(all_agent_cells)
unique_count = len(unique_global_cells)

duplicate_exploration = (
    total_agent_cells - unique_count
)

if total_agent_cells > 0:
    redundancy_fraction = (
        duplicate_exploration / total_agent_cells
    )
else:
    redundancy_fraction = 0.0

print("\nCells visited by each agent:")

for agent in env.agents:
    print(
        f"Agent {agent.agent_id}: "
        f"{len(agent.visited)}"
    )

print("\nTeam statistics:")
print("Total agent-cell visits:", total_agent_cells)
print("Unique cells explored:", unique_count)
print("Duplicate exploration:", duplicate_exploration)
print(
    "Redundancy fraction:",
    round(redundancy_fraction, 3),
)
