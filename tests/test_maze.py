import jax
import jax.numpy as jnp
import numpy as np
import pytest

from popjym.core.maze import GOAL, NONE, OBSTACLE
from popjym.envs import LabyrinthEscape, LabyrinthExplore
from tests.maze import maze_paths


def test_shortest_path_reaches_goal():
    env = LabyrinthEscape()
    key = jax.random.key(0)
    _, state = env.reset(key)
    grid = np.asarray(state.grid)
    start = tuple(np.asarray(state.position))
    goal = tuple(np.argwhere(grid == GOAL)[0])
    actions = maze_paths(grid, start)[goal]

    total = 0.0
    for index, action in enumerate(actions):
        _, state, reward, terminated, truncated, _ = env.step(key, state, action)
        total += float(reward)
        assert bool(terminated) == (index == len(actions) - 1)
        assert not bool(truncated)
    assert np.isclose(total, 1.0 + len(actions) * env.neg_reward_scale)


def test_maze_is_connected_and_agent_never_enters_walls():
    env = LabyrinthExplore()
    key = jax.random.key(0)
    _, state = env.reset(key)
    grid = np.asarray(state.grid)
    start = tuple(np.asarray(state.position))
    assert len(maze_paths(grid, start)) == np.count_nonzero(grid != OBSTACLE)

    for action in range(4):
        _, moved, *_ = env.step(key, state, action)
        assert grid[tuple(np.asarray(moved.position))] != OBSTACLE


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
