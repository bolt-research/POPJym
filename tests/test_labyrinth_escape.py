from collections import deque

import jax.numpy as jnp
import numpy as np

from popgym_jax.core.maze import GOAL, OBSTACLE
from popgym_jax.envs.labyrinth_escape import LabyrinthEscape
from tests.base_env_test import key_stream


def test_shortest_path_reaches_goal():
    env = LabyrinthEscape()
    keys = key_stream()
    _, state = env.reset(next(keys))
    grid = np.asarray(state.grid)
    start = tuple(np.asarray(state.position))
    goal = tuple(np.argwhere(grid == GOAL)[0])
    action_delta = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}
    queue = deque([start])
    parent = {start: None}
    parent_action = {}
    while queue:
        position = queue.popleft()
        if position == goal:
            break
        for action, (dy, dx) in action_delta.items():
            neighbor = (position[0] + dy, position[1] + dx)
            if (
                0 <= neighbor[0] < grid.shape[0]
                and 0 <= neighbor[1] < grid.shape[1]
                and grid[neighbor] != OBSTACLE
                and neighbor not in parent
            ):
                parent[neighbor] = position
                parent_action[neighbor] = action
                queue.append(neighbor)

    actions = []
    position = goal
    while parent[position] is not None:
        actions.append(parent_action[position])
        position = parent[position]
    actions.reverse()

    total = 0.0
    for index, action in enumerate(actions):
        _, state, reward, terminated, truncated, _ = env.step(
            next(keys), state, jnp.int32(action)
        )
        total += float(reward)
        assert bool(terminated) == (index == len(actions) - 1)
        assert not bool(truncated)
    assert np.isclose(total, 1.0 + len(actions) * env.neg_reward_scale)
