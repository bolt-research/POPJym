import jax.numpy as jnp
import numpy as np

from popgym_jax.envs.count_recall import CountRecall
from tests.base_env_test import key_stream


def test_perfect_episode_returns_one():
    env = CountRecall()
    keys = key_stream()
    obs, state = env.reset(next(keys))
    counts = np.zeros(env.num_distinct_cards, dtype=np.int32)
    counts[int(obs[0])] += 1
    action = counts[int(obs[1])]
    total = 0.0
    done = False
    while not done:
        obs, state, reward, terminated, truncated, _ = env.step(
            next(keys), state, jnp.int32(action)
        )
        total += float(reward)
        counts[int(obs[0])] += 1
        action = counts[int(obs[1])]
        done = bool(terminated or truncated)
    assert np.isclose(total, 1.0)
