import jax.numpy as jnp
import numpy as np

from popgym_jax.envs.higher_lower import HigherLower
from tests.base_env_test import key_stream


def test_always_higher_reward_matches_observed_ranks():
    env = HigherLower()
    keys = key_stream()
    obs, state = env.reset(next(keys))
    ranks = [int(obs)]
    rewards = []
    done = False
    while not done:
        obs, state, reward, terminated, truncated, _ = env.step(
            next(keys), state, jnp.int32(0)
        )
        ranks.append(int(obs))
        rewards.append(float(reward))
        done = bool(terminated or truncated)
    expected = sum(b > a for a, b in zip(ranks, ranks[1:]))
    expected -= sum(b < a for a, b in zip(ranks, ranks[1:]))
    assert np.isclose(sum(rewards), expected / env.deck_size)
