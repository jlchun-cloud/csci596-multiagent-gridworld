class Agent:
    def __init__(self, agent_id, start_position):
        self.agent_id = agent_id
        self.position = start_position

        # Stores cells this agent has checked
        self.visited = {}

        # Stores observations that have not yet been shared
        self.new_observations = []

    def record_observation(self, position, timestep, found_goal):
        self.visited[position] = {
            "timestep": timestep,
            "found_goal": found_goal,
        }

        self.new_observations.append(
            (
                position[0],
                position[1],
                timestep,
                int(found_goal),
            )
        )

    def get_new_observations(self):
        updates = self.new_observations.copy()
        self.new_observations.clear()
        return updates

