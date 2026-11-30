import jax
import jax.numpy as jnp
import numpy as np
import pytest

from popjym.core.maze import NONE, OBSTACLE
from popjym.envs import LabyrinthEscape, LabyrinthExplore


@pytest.mark.parametrize("dims", [(6, 10), (10, 6)])
def test_rectangular_views_match_popgym(dims):
    popgym = pytest.importorskip("popgym")
    ref = popgym.envs.LabyrinthEscape(maze_dims=dims)
    ref.reset(seed=0)
    env = LabyrinthEscape(maze_dims=dims)
    _, state = env.reset(jax.random.key(0))
    state = state._replace(grid=jnp.array(ref.maze.grid, dtype=jnp.int32))
    positions = np.argwhere(ref.maze.grid != OBSTACLE)

    expected = []
    for position in positions:
        ref.position = tuple(position)
        expected.append(ref.get_obs(NONE))
    actual = jax.vmap(lambda pos: env.get_obs(state._replace(position=pos)))(
        jnp.asarray(positions, dtype=jnp.int32)
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("env_cls", [LabyrinthEscape, LabyrinthExplore])
@pytest.mark.parametrize("limit, flags", [(1, [False, False]), (3, [False, True])])
def test_maze_time_limit_is_checked_after_a_step(env_cls, limit, flags):
    env = env_cls(episode_length=limit)
    key = jax.random.key(0)
    _, state = env.reset(key)
    assert not bool(env.is_truncated(state))
    for flag in flags:
        _, state, _, _, truncated, _ = env.step(key, state, 0)
        assert bool(truncated) == flag
        assert bool(env.is_truncated(state)) == flag


def test_maze_scan_keeps_position_dtype_with_x64():
    env = LabyrinthEscape()
    with jax.experimental.enable_x64():
        key = jax.random.key(0)
        _, state = env.reset(key)

        def step(state, action):
            _, state, reward, _, _, _ = env.step(key, state, action)
            return state, reward

        state, _ = jax.lax.scan(step, state, jnp.array([0, 1]))
        assert state.position.dtype == jnp.int32
