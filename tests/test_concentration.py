import jax.numpy as jnp
import numpy as np

from popgym_jax.envs.concentration import Concentration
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
