import numpy as np

from popgym_jax.envs.repeat_first import RepeatFirst
from tests.base_env_test import key_stream


def test_perfect_episode_returns_one():
    env = RepeatFirst()
    keys = key_stream()
    first, state = env.reset(next(keys))
    total = 0.0
    steps = 0
    done = False
    while not done:
        _, state, reward, terminated, truncated, _ = env.step(next(keys), state, first)
        total += float(reward)
        steps += 1
        done = bool(terminated or truncated)
    assert steps == 51
    assert np.isclose(total, 1.0)
