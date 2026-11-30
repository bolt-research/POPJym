import jax
import jax.numpy as jnp
import numpy as np

from popjym.envs.higher_lower import HigherLower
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


def test_rank_counts_match_upstream_uint8_wrap_with_64_decks():
    env = HigherLower(num_decks=64)
    key = jax.random.key(0)
    _, state = env.reset(key)
    state = jax.lax.fori_loop(
        0, env.max_episode_length, lambda _, s: env.step(key, s, 0)[1], state
    )
    assert bool(env.is_terminated(state))
    np.testing.assert_array_equal(env.get_state(state), np.zeros(13))
