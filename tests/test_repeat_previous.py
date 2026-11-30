import jax.numpy as jnp
import numpy as np
import pytest

from popjym.envs.repeat_previous import RepeatPrevious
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


def test_k_zero_scores_every_guess_against_the_first_card():
    env = RepeatPrevious(k=0)
    keys = key_stream()
    first, state = env.reset(next(keys))
    privileged = env.get_state(state)
    history, _ = privileged
    assert history.shape == (0,)
    assert env.state_space.flatten(privileged).shape == (4,)
    for t in range(1, env.num_cards):
        guess = first if t % 2 else (first + 1) % 4
        _, state, reward, terminated, truncated, _ = env.step(next(keys), state, guess)
        np.testing.assert_allclose(reward, (1 if t % 2 else -1) / env.num_cards)
        assert bool(terminated) == (t == env.max_episode_length)
        assert not bool(truncated)
    with pytest.raises(ValueError, match="broadcast"):
        env.get_state(state)
