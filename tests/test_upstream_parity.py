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


def synchronize(env, ref, obs, state):
    name = type(env).__name__
    if name in ("RepeatFirst", "RepeatPrevious", "HigherLower", "Autoencode"):
        state = state._replace(deck=jnp.asarray(ref.deck.idx, jnp.int32))
    if name == "RepeatFirst":
        state = state._replace(
            first=jnp.int32(obs), dealt_counts=jnp.asarray(ref.dealt_cards, jnp.int32)
        )
    elif name == "RepeatPrevious":
        state = state._replace(
            history=state.history.at[0].set(obs),
            dealt_counts=jnp.asarray(ref.dealt_cards, jnp.int32),
        )
    elif name == "HigherLower":
        state = state._replace(
            current_rank=jnp.int32(obs), rank_counts=jnp.asarray(ref.state, jnp.int32)
        )
    elif name == "CountRecall":
        state = state._replace(
            value_deck=jnp.asarray(ref.value_deck.idx, jnp.int32),
            query_deck=jnp.asarray(ref.query_deck.idx, jnp.int32),
            counts=jnp.asarray(ref.counts, jnp.int32),
            query_counts=jnp.asarray(ref.query_counts, jnp.int32),
            query=jnp.int32(ref.query),
            last_obs=jnp.asarray(obs, jnp.int32),
        )
    elif name == "Battleship":
        state = state._replace(board=jnp.asarray(ref.board, bool))
    elif name == "MineSweeper":
        state = state._replace(
            hidden_grid=jnp.asarray(ref.hidden_grid),
            neighbor_grid=jnp.asarray(ref.neighbor_grid),
        )
    elif name == "Concentration":
        state = state._replace(card_values=jnp.asarray(ref.state, jnp.int32))
    elif name == "MultiarmedBandit":
        state = state._replace(bandits=jnp.asarray(ref.bandits))
    elif "CartPole" in name or "Pendulum" in name:
        state = state._replace(
            physical=jnp.asarray(ref.state, jnp.float32), last_obs=jnp.asarray(obs)
        )
        if name == "VelocityOnlyCartPole":
            # Deliberate correction: upstream reset emits positions instead.
            state = state._replace(last_obs=state.physical[jnp.array([1, 3])])
    elif name.startswith("Labyrinth"):
        state = state._replace(
            grid=jnp.asarray(ref.maze.grid, jnp.int32),
            explored=jnp.asarray(ref.explored, bool),
            position=jnp.asarray(ref.position, jnp.int32),
        )
    return state


class SharedDraw:
    def __init__(self, key):
        self.key = key

    def random(self):
        return float(jax.random.uniform(self.key))

    def normal(self, mean, sigma):
        return mean + np.asarray(jax.random.normal(self.key, np.shape(sigma))) * sigma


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
    name = type(env).__name__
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


@pytest.mark.parametrize("env_cls", envs.ALL_BASE)
def test_full_trajectory_and_privileged_state_match_upstream(env_cls):
    env, ref = env_cls(), getattr(popgym.envs, env_cls.__name__)()
    obs, _ = ref.reset(seed=17)
    _, state = env.reset(jax.random.key(3))
    state = synchronize(env, ref, obs, state)
    assert_tree_close(env.get_state(state), ref.get_state())
    if env_cls.__name__ != "VelocityOnlyCartPole":
        assert_tree_close(env.get_obs(state), obs)
    step = jax.jit(env.step)
    for t, action in enumerate(action_sequence(env, ref, np.random.default_rng(9))):
        key = jax.random.key(t + 100)
        if "Noisy" in env_cls.__name__ or env_cls.__name__ == "MultiarmedBandit":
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
        assert_tree_close(env.get_obs(state), actual)
        assert bool(env.is_terminated(state)) == terminated
        assert bool(env.is_truncated(state)) == truncated
        for key in info:
            assert_tree_close(actual_info[key], info[key])
        if terminated or truncated:
            break
    else:
        pytest.fail("Scripted trajectory did not reach an episode boundary")
