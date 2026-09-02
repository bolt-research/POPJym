import jax.numpy as jnp
import numpy as np

from popgym_jax import make
from popgym_jax.envs.autoencode import (
    Autoencode,
    AutoencodeEasy,
    AutoencodeHard,
    AutoencodeMedium,
)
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


def test_difficulty_variants_and_easy_registration():
    assert Autoencode().num_decks == 1
    assert AutoencodeEasy().num_decks == 1
    assert AutoencodeMedium().num_decks == 2
    assert AutoencodeHard().num_decks == 3
    assert isinstance(make("AutoencodeEasy"), AutoencodeEasy)
