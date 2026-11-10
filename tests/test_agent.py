from agents.agent import Agent


agent = Agent(
    agent_id=0,
    start_position=(5, 49),
)

agent.record_observation(
    position=(5, 49),
    timestep=0,
    found_goal=False,
)

agent.record_observation(
    position=(6, 49),
    timestep=1,
    found_goal=False,
)

print("Visited cells:")
print(agent.visited)

print("\nNew observations:")
print(agent.get_new_observations())

print("\nAfter getting observations:")
print(agent.new_observations)
