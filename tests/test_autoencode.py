import jax.numpy as jnp
import numpy as np

from popjym.envs.autoencode import Autoencode
from tests.base_env_test import key_stream


def test_perfect_episode_returns_one():
    env = Autoencode()
    keys = key_stream()
    obs, state = env.reset(next(keys))
    sequence = [int(obs[1])]
    while int(obs[0]) == env.WATCH:
        obs, state, reward, terminated, truncated, _ = env.step(
            next(keys), state, jnp.int32(0)
        )
        sequence.append(int(obs[1]))
        assert float(reward) == 0.0
        assert not bool(terminated or truncated)

    total = 0.0
    for action in reversed(sequence):
        obs, state, reward, terminated, truncated, _ = env.step(
            next(keys), state, jnp.int32(action)
        )
        total += float(reward)
    assert bool(terminated)
    assert not bool(truncated)
    assert np.isclose(total, 1.0)
