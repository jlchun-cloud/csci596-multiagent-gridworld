from env.gridworld import GridWorld


env = GridWorld(
    grid_size=64,
    num_agents=8,
)

env.reset(seed=42)

print("Agent positions:")

for agent in env.agents:
    print(
        f"Agent {agent.agent_id}: "
        f"{agent.position}"
    )

print("\nHidden goal:")
print(env.goal_position)

print("\nMove Agent 0 right")

found = env.move_agent(
    agent_id=0,
    action="right",
)

print("New position:")
print(env.agents[0].position)

print("\nAgent 0 visited cells:")
print(env.agents[0].visited)

print("\nAgent 0 new observations:")
print(
    env.agents[0].new_observations
)

print("\nFound goal:")
print(found)
