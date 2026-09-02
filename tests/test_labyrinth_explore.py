import jax.numpy as jnp
import numpy as np

from popgym_jax.envs.labyrinth_explore import LabyrinthExplore
from tests.base_env_test import key_stream


def test_maze_is_connected_and_agent_never_enters_walls():
    env = LabyrinthExplore()
    keys = key_stream()
    _, state = env.reset(next(keys))
    grid = np.asarray(state.grid)
    start = tuple(np.asarray(state.position))
    seen = {start}
    stack = [start]
    while stack:
        y, x = stack.pop()
        for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            neighbor = (y + dy, x + dx)
            if (
                0 <= neighbor[0] < grid.shape[0]
                and 0 <= neighbor[1] < grid.shape[1]
                and grid[neighbor] != 1
                and neighbor not in seen
            ):
                seen.add(neighbor)
                stack.append(neighbor)
    assert len(seen) == int(np.sum(grid != 1))

    for action in [0, 2, 1, 3] * 10:
        _, state, _, terminated, truncated, _ = env.step(
            next(keys), state, jnp.int32(action)
        )
        position = tuple(np.asarray(state.position))
        assert int(state.grid[position]) != 1
        if bool(terminated or truncated):
            break
