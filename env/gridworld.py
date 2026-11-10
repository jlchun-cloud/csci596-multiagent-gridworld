import numpy as np

from agents.agent import Agent


class GridWorld:
    def __init__(self, grid_size=64, num_agents=8):
        self.grid_size = grid_size
        self.num_agents = num_agents

        self.agents = []
        self.goal_position = None
        self.step_count = 0

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)

        self.step_count = 0
        self.agents = []

        for agent_id in range(self.num_agents):
            position = tuple(
                int(x)
                for x in rng.integers(
                    0,
                    self.grid_size,
                    size=2,
                )
            )

            agent = Agent(
                agent_id=agent_id,
                start_position=position,
            )

            self.agents.append(agent)

        self.goal_position = tuple(
            int(x)
            for x in rng.integers(
                0,
                self.grid_size,
                size=2,
            )
        )

        # Agents observe their starting cells
        for agent in self.agents:
            found_goal = (
                agent.position == self.goal_position
            )

            agent.record_observation(
                position=agent.position,
                timestep=self.step_count,
                found_goal=found_goal,
            )

        return self.agents

    def move_agent(self, agent_id, action):
        agent = self.agents[agent_id]

        x, y = agent.position

        if action == "up":
            y += 1
        elif action == "down":
            y -= 1
        elif action == "left":
            x -= 1
        elif action == "right":
            x += 1
        else:
            raise ValueError(
                f"Unknown action: {action}"
            )

        x = max(
            0,
            min(self.grid_size - 1, x)
        )

        y = max(
            0,
            min(self.grid_size - 1, y)
        )

        agent.position = (x, y)

        self.step_count += 1

        found_goal = (
            agent.position == self.goal_position
        )

        agent.record_observation(
            position=agent.position,
            timestep=self.step_count,
            found_goal=found_goal,
        )

        return found_goal
