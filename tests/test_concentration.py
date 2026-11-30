import jax.numpy as jnp
import numpy as np

from popjym.envs.concentration import Concentration
from tests.base_env_test import key_stream


def test_perfect_episode_returns_one():
    env = Concentration()
    keys = key_stream()
    _, state = env.reset(next(keys))
    values = np.asarray(state.card_values)
    total = 0.0
    terminated = False
    for value in np.unique(values):
        positions = np.flatnonzero(values == value)
        for left, right in positions.reshape(-1, 2):
            for action in (left, right):
                _, state, reward, terminated, truncated, _ = env.step(
                    next(keys), state, jnp.int32(action)
                )
                total += float(reward)
                assert not bool(truncated)
    assert bool(terminated)
    assert np.isclose(total, 1.0)


def test_mismatched_cards_are_visible_in_the_step_then_face_down_on_the_board():
    env = Concentration()
    keys = key_stream()
    face_down, state = env.reset(next(keys))
    values = np.asarray(state.card_values)
    other = int(np.flatnonzero(values != values[0])[0])

    first, state, *_ = env.step(next(keys), state, 0)
    np.testing.assert_array_equal(env.get_obs(state), first)
    second, state, *_ = env.step(next(keys), state, other)

    np.testing.assert_array_equal(np.asarray(second)[[0, other]], values[[0, other]])
    np.testing.assert_array_equal(env.last_observation(state), second)
    np.testing.assert_array_equal(env.get_obs(state), face_down)
