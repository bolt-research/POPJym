"""Differential tests against POPGym 1.0.7, with shared latent initial states.

Install the reference extra to run. PRNG implementations intentionally differ;
boards/decks/physics and stochastic draws are synchronized before comparison.
"""

from collections import defaultdict, deque

import jax
import jax.numpy as jnp
import numpy as np
import pytest

popgym = pytest.importorskip("popgym")
import popjym
from popjym import envs


def assert_tree_close(actual, expected):
    if isinstance(expected, tuple):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            assert_tree_close(a, e)
    else:
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-6)


def compare_space(actual, expected):
    if hasattr(expected, "spaces"):
        for a, e in zip(actual.spaces, expected.spaces):
            compare_space(a, e)
    else:
        assert actual.shape == expected.shape
        for attr in ("n", "nvec", "low", "high"):
            if hasattr(expected, attr):
                np.testing.assert_allclose(
                    getattr(actual, attr), getattr(expected, attr)
                )


@pytest.mark.parametrize("env_id", popjym.registered_envs)
def test_all_difficulty_spaces_and_metadata_match_upstream(env_id):
    env = popjym.make(env_id)
    ref = getattr(popgym.envs, env_id)()
    for attr in ("action_space", "observation_space", "state_space"):
        compare_space(getattr(env, attr), getattr(ref, attr))
    assert env.obs_requires_prev_action == ref.obs_requires_prev_action
    assert env.observability_level == ref.observability_level
    limit = getattr(ref, "max_episode_length", getattr(ref, "episode_length", None))
    if limit is not None:
        assert env.max_episode_length == limit


def family_name(env):
    return next(cls.__name__ for cls in type(env).__mro__ if cls in envs.ALL_BASE)


def synchronize(env, ref, obs, state):
    # Own the initial buffers: upstream step() mutates its NumPy arrays in place.
    # jnp.asarray can alias aligned CPU buffers, so explicitly request copies.
    name = family_name(env)
    if name in ("RepeatFirst", "RepeatPrevious", "HigherLower", "Autoencode"):
        state = state._replace(deck=jnp.array(ref.deck.idx, jnp.int32, copy=True))
    if name == "RepeatFirst":
        state = state._replace(
            first=jnp.int32(obs),
            dealt_counts=jnp.array(ref.dealt_cards, jnp.int32, copy=True),
        )
    elif name == "RepeatPrevious":
        state = state._replace(
            history=state.history.at[0].set(obs),
            dealt_counts=jnp.array(ref.dealt_cards, jnp.int32, copy=True),
        )
    elif name == "HigherLower":
        state = state._replace(
            current_rank=jnp.int32(obs),
            rank_counts=jnp.array(ref.state, copy=True),
        )
    elif name == "CountRecall":
        state = state._replace(
            value_deck=jnp.array(ref.value_deck.idx, jnp.int32, copy=True),
            query_deck=jnp.array(ref.query_deck.idx, jnp.int32, copy=True),
            counts=jnp.array(ref.counts, jnp.int32, copy=True),
            query_counts=jnp.array(ref.query_counts, jnp.int32, copy=True),
            query=jnp.int32(ref.query),
            last_obs=jnp.array(obs, jnp.int32, copy=True),
        )
    elif name == "Battleship":
        state = state._replace(board=jnp.array(ref.board, bool, copy=True))
    elif name == "MineSweeper":
        state = state._replace(
            hidden_grid=jnp.array(ref.hidden_grid, copy=True),
            neighbor_grid=jnp.array(ref.neighbor_grid, copy=True),
        )
    elif name == "Concentration":
        state = state._replace(card_values=jnp.array(ref.state, jnp.int32, copy=True))
    elif name == "MultiarmedBandit":
        state = state._replace(bandits=jnp.array(ref.bandits, copy=True))
    elif "CartPole" in name or "Pendulum" in name:
        state = state._replace(
            physical=jnp.array(ref.state, jnp.float64, copy=True),
            last_obs=jnp.array(obs, copy=True),
        )
    elif name.startswith("Labyrinth"):
        state = state._replace(
            grid=jnp.array(ref.maze.grid, jnp.int32, copy=True),
            explored=jnp.array(ref.explored, bool, copy=True),
            position=jnp.array(ref.position, jnp.int32, copy=True),
        )
    return state


def test_minesweeper_reference_mutation_does_not_change_synchronized_state():
    env, ref = envs.MineSweeper(), popgym.envs.MineSweeper()
    obs, _ = ref.reset(seed=17)
    # Aligned NumPy buffers allow CPU JAX to share storage with jnp.asarray.
    # Force that layout instead of depending on the host allocator or OS.
    for name in ("hidden_grid", "neighbor_grid"):
        original = getattr(ref, name)
        storage = np.empty(original.nbytes + 256, dtype=np.uint8)
        offset = -storage.ctypes.data % 256
        aligned = storage[offset : offset + original.nbytes].view(original.dtype)
        aligned = aligned.reshape(original.shape)
        aligned[:] = original
        setattr(ref, name, aligned)
    _, state = env.reset(jax.random.key(3))
    state = jax.block_until_ready(synchronize(env, ref, obs, state))
    hidden = np.array(state.hidden_grid, copy=True)
    neighbors = np.array(state.neighbor_grid, copy=True)
    action = np.argwhere(ref.hidden_grid == 0)[0]

    expected, reward, terminated, truncated, _ = ref.step(action)
    np.testing.assert_array_equal(state.hidden_grid, hidden)
    actual, _, r, term, trunc, _ = jax.jit(env.step)(
        jax.random.key(100), state, jnp.asarray(action)
    )
    assert_tree_close(actual, expected)
    assert_tree_close(r, reward)
    assert bool(term) == terminated
    assert bool(trunc) == truncated

    ref.neighbor_grid.fill(-1)
    np.testing.assert_array_equal(state.neighbor_grid, neighbors)


class SharedDraw:
    def __init__(self, key):
        self.key = key

    def random(self):
        return float(jax.random.uniform(self.key, dtype=jnp.float32))

    def normal(self, mean, sigma):
        draw = jax.random.normal(self.key, np.shape(sigma), dtype=jnp.float64)
        return mean + np.asarray(draw) * sigma


def maze_route(grid, start, goal):
    queue, previous = deque([start]), {start: None}
    deltas = [(0, -1), (0, 1), (-1, 0), (1, 0)]
    while queue:
        pos = queue.popleft()
        if pos == goal:
            break
        for action, (dy, dx) in enumerate(deltas):
            nxt = pos[0] + dy, pos[1] + dx
            if (
                0 <= nxt[0] < grid.shape[0]
                and 0 <= nxt[1] < grid.shape[1]
                and grid[nxt] != 1
                and nxt not in previous
            ):
                previous[nxt] = (pos, action)
                queue.append(nxt)
    result = []
    while previous[goal] is not None:
        goal, action = previous[goal]
        result.append(action)
    return result[::-1]


def action_sequence(env, ref, rng):
    name = family_name(env)
    if name == "Concentration":
        groups = defaultdict(list)
        for i, value in enumerate(ref.state):
            groups[value].append(i)
        return [0, 0] + [i for group in groups.values() for i in group]
    if name == "MineSweeper":
        return np.argwhere(ref.hidden_grid == 0).tolist()
    if name == "Battleship":
        return [[0, 0], [0, 0]] + np.argwhere(ref.board == 1).tolist()
    if name.startswith("Labyrinth"):
        grid, position = ref.maze.grid, ref.position
        goals = (
            [ref.maze.end]
            if name.endswith("Escape")
            else list(map(tuple, np.argwhere(grid != 1)))
        )
        route = []
        for goal in goals:
            route.extend(maze_route(grid, position, goal))
            position = goal
        return route
    if "Pendulum" in name:
        return rng.uniform(-2, 2, (env.max_episode_length, 1)).astype(np.float32)
    return rng.integers(env.action_space.n, size=env.max_episode_length)


@pytest.mark.parametrize("env_cls", envs.ALL)
def test_full_trajectory_and_privileged_state_match_upstream(env_cls):
    env, ref = env_cls(), getattr(popgym.envs, env_cls.__name__)()
    name = family_name(env)
    obs, _ = ref.reset(seed=17)
    _, state = env.reset(jax.random.key(3))
    state = synchronize(env, ref, obs, state)
    assert_tree_close(env.get_state(state), ref.get_state())
    assert_tree_close(env.get_obs(state), obs)
    step = jax.jit(env.step)
    for t, action in enumerate(action_sequence(env, ref, np.random.default_rng(9))):
        key = jax.random.key(t + 100)
        if "Noisy" in name or name == "MultiarmedBandit":
            ref._np_random = SharedDraw(key)
        expected, reward, terminated, truncated, info = ref.step(action)
        actual, state, r, term, trunc, actual_info = step(
            key, state, jnp.asarray(action)
        )
        assert_tree_close(actual, expected)
        assert_tree_close(r, reward)
        assert bool(term) == terminated
        assert bool(trunc) == truncated
        assert_tree_close(env.get_state(state), ref.get_state())
        assert_tree_close(env.last_observation(state), actual)
        if name == "Concentration":
            assert_tree_close(env.get_obs(state), ref.get_obs())
        assert bool(env.is_terminated(state)) == terminated
        assert bool(env.is_truncated(state)) == truncated
        for key in info:
            assert_tree_close(actual_info[key], info[key])
        if terminated or truncated:
            break
    else:
        pytest.fail("Scripted trajectory did not reach an episode boundary")
