import numpy as np

from agents.agent import Agent


class GridWorld:
    def __init__(self, grid_size=64, num_agents=8):
        self.grid_size = grid_size
        self.num_agents = num_agents

        self.agents = []
        self.goal_position = None
        self.step_count = 0
        self.seed = None

    def sample_agent_position(self, seed, agent_id):
        """
        Agent i always gets its own RNG stream based only on:
            (seed, agent_id)
        """
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [int(seed), int(agent_id)]
            )
        )

        return tuple(
            int(x)
            for x in rng.integers(
                0,
                self.grid_size,
                size=2,
            )
        )

    def sample_goal_position(self, seed):
        """
        Goal uses a separate RNG stream from all agents.
        """
        goal_stream_id = 2**32 - 1

        rng = np.random.default_rng(
            np.random.SeedSequence(
                [int(seed), goal_stream_id]
            )
        )

        return tuple(
            int(x)
            for x in rng.integers(
                0,
                self.grid_size,
                size=2,
            )
        )

    def reset(self, seed=None, agent_ids=None):
        if seed is None:
            seed = int(
                np.random.default_rng().integers(
                    0,
                    2**32 - 1,
                )
            )

        self.seed = int(seed)
        self.step_count = 0
        self.agents = []

        ids = range(self.num_agents) if agent_ids is None else agent_ids

        for agent_id in ids:
            position = self.sample_agent_position(
                seed=self.seed,
                agent_id=agent_id,
            )

            agent = Agent(
                agent_id=agent_id,
                start_position=position,
            )

            self.agents.append(agent)

        self.goal_position = self.sample_goal_position(
            self.seed
        )

        # Round 0 = starting observation
        for agent in self.agents:

            found_goal = (
                agent.position
                == self.goal_position
            )

            agent.record_observation(
                position=agent.position,
                timestep=0,
                found_goal=found_goal,
            )

        return self.agents

    def _next_position(self, position, action):
        x, y = position

        if action == "up":
            y += 1

        elif action == "down":
            y -= 1

        elif action == "left":
            x -= 1

        elif action == "right":
            x += 1

        elif action is None:
            return position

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

        return (x, y)

    def apply_actions(self, actions, timestep):
        """
        Two-phase round update:

        Phase 1:
            Compute every agent's next position
            WITHOUT changing any agent state.

        Phase 2:
            Apply all positions and record all
            observations with the SAME timestep.
        """

        next_positions = {}

        # PHASE 1: compute
        for agent in self.agents:

            action = actions.get(
                agent.agent_id
            )

            if action is None:
                continue

            next_positions[
                agent.agent_id
            ] = self._next_position(
                agent.position,
                action,
            )

        # PHASE 2: apply
        found_agents = []

        for agent in self.agents:

            if (
                agent.agent_id
                not in next_positions
            ):
                continue

            agent.position = next_positions[
                agent.agent_id
            ]

            found_goal = (
                agent.position
                == self.goal_position
            )

            agent.record_observation(
                position=agent.position,
                timestep=timestep,
                found_goal=found_goal,
            )

            if found_goal:
                found_agents.append(
                    agent.agent_id
                )

        # Time advances ONCE for the round.
        self.step_count = timestep

        return found_agents

    def move_agent(
        self,
        agent_id,
        action,
        timestep=None,
    ):
        """
        Convenience helper for single-agent tests.

        Multi-agent experiments should use
        apply_actions() instead.
        """

        if timestep is None:
            timestep = self.step_count + 1

        found_agents = self.apply_actions(
            actions={agent_id: action},
            timestep=timestep,
        )

        return agent_id in found_agents
