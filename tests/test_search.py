from env.gridworld import GridWorld
from agents.scripted_policy import choose_action


env = GridWorld(
    grid_size=8,
    num_agents=1,
)

env.reset(seed=42)

agent = env.agents[0]

# Force a simple starting position for this test
agent.position = (0, 0)
agent.visited = {}
agent.new_observations = []

agent.record_observation(
    position=agent.position,
    timestep=0,
    found_goal=(agent.position == env.goal_position),
)

print("Starting position:", agent.position)
print("Hidden goal:", env.goal_position)

max_steps = 100

for step in range(max_steps):

    action = choose_action(
        agent,
        env.grid_size,
    )

    found_goal = env.move_agent(
        agent_id=0,
        action=action,
    )

    print(
        f"Step {step + 1}: "
        f"action={action}, "
        f"position={agent.position}"
    )

    if found_goal:
        print("\nGOAL FOUND!")
        print("Steps:", step + 1)
        break

else:
    print("\nGoal not found within", max_steps, "steps.")

print("\nUnique visited cells:")
print(len(agent.visited))
