import jax.numpy as jnp
import numpy as np

from popgym_jax.envs.repeat_previous import RepeatPrevious
from tests.base_env_test import key_stream


def test_k_two_perfect_episode_returns_one():
    env = RepeatPrevious(k=2)
    keys = key_stream()
    obs, state = env.reset(next(keys))
    observations = [int(obs)]
    total = 0.0
    done = False
    while not done:
        action = observations[-2] if len(observations) >= 2 else 0
        obs, state, reward, terminated, truncated, _ = env.step(
            next(keys), state, jnp.int32(action)
        )
        observations.append(int(obs))
        total += float(reward)
        done = bool(terminated or truncated)
    assert len(observations) == 52
    assert np.isclose(total, 1.0)
