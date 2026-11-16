from env.gridworld import GridWorld
from agents.scripted_policy import choose_action


EXPERIMENT_SEED = 42


def run_experiment(sync_interval):

    env = GridWorld(
        grid_size=8,
        num_agents=4,
    )

    env.reset(
        seed=EXPERIMENT_SEED
    )

    # Fixed regression-test layout.
    env.goal_position = (5, 3)

    start_positions = [
        (0, 0),
        (7, 0),
        (0, 7),
        (7, 7),
    ]

    for agent, position in zip(
        env.agents,
        start_positions,
    ):

        agent.position = position
        agent.visited = {}
        agent.new_observations = []

        agent.record_observation(
            position=position,
            timestep=0,
            found_goal=(
                position
                == env.goal_position
            ),
        )

    shared_visited = set()

    total_updates_sent = 0
    sync_count = 0

    max_rounds = 100

    goal_found = False
    goal_round = None
    winner = None

    for round_num in range(
        1,
        max_rounds + 1,
    ):

        # ---------------------------
        # COMMUNICATION PHASE
        # ---------------------------

        if (
            sync_interval is not None
            and
            (round_num - 1)
            % sync_interval
            == 0
        ):

            sync_count += 1

            for agent in env.agents:

                updates = (
                    agent
                    .get_new_observations()
                )

                total_updates_sent += (
                    len(updates)
                )

                for (
                    x,
                    y,
                    timestep,
                    result,
                ) in updates:

                    shared_visited.add(
                        (x, y)
                    )

        # Freeze the shared knowledge used
        # for this round's decisions.
        shared_snapshot = frozenset(
            shared_visited
        )

        # ---------------------------
        # PHASE 1:
        # ALL AGENTS DECIDE
        # ---------------------------

        actions = {}

        for agent in env.agents:

            actions[
                agent.agent_id
            ] = choose_action(
                agent,
                env.grid_size,
                shared_visited=(
                    shared_snapshot
                ),
                seed=EXPERIMENT_SEED,
                round_num=round_num,
            )

        # ---------------------------
        # PHASE 2:
        # ALL AGENTS MOVE
        # ---------------------------

        found_agents = (
            env.apply_actions(
                actions=actions,
                timestep=round_num,
            )
        )

        if found_agents:

            goal_found = True
            goal_round = round_num

            # Deterministic winner if
            # several agents find the goal
            # in the same round.
            winner = min(
                found_agents
            )

            break

    # ---------------------------
    # METRICS
    # ---------------------------

    all_agent_cells = []

    for agent in env.agents:

        all_agent_cells.extend(
            agent.visited.keys()
        )

    total_agent_cells = len(
        all_agent_cells
    )

    unique_global_cells = set(
        all_agent_cells
    )

    unique_count = len(
        unique_global_cells
    )

    duplicate_exploration = (
        total_agent_cells
        - unique_count
    )

    if total_agent_cells > 0:

        redundancy_fraction = (
            duplicate_exploration
            / total_agent_cells
        )

    else:
        redundancy_fraction = 0.0

    return {
        "goal_found": goal_found,
        "winner": winner,
        "goal_round": goal_round,
        "total_agent_cells":
            total_agent_cells,
        "unique_cells":
            unique_count,
        "duplicates":
            duplicate_exploration,
        "redundancy":
            redundancy_fraction,
        "updates_sent":
            total_updates_sent,
        "sync_count":
            sync_count,
    }


settings = [
    None,
    20,
    5,
    1,
]


for setting in settings:

    result = run_experiment(
        setting
    )

    if setting is None:
        label = "No sharing"

    else:
        label = f"K = {setting}"

    print(
        "\n-------------------------"
    )

    print(label)

    print(
        "-------------------------"
    )

    print(
        "Goal found:",
        result["goal_found"],
    )

    print(
        "Winning agent:",
        result["winner"],
    )

    print(
        "Goal round:",
        result["goal_round"],
    )

    print(
        "Total agent-cell coverage:",
        result[
            "total_agent_cells"
        ],
    )

    print(
        "Unique team cells:",
        result["unique_cells"],
    )

    print(
        "Duplicate exploration:",
        result["duplicates"],
    )

    print(
        "Redundancy fraction:",
        round(
            result["redundancy"],
            3,
        ),
    )

    print(
        "Synchronization events:",
        result["sync_count"],
    )

    print(
        "Updates sent:",
        result["updates_sent"],
    )
