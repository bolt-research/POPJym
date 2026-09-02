import jax.numpy as jnp

from popgym_jax.envs.multiarmed_bandit import MultiarmedBandit
from tests.base_env_test import key_stream


def test_truncates_at_configured_horizon():
    env = MultiarmedBandit(episode_length=5)
    keys = key_stream()
    _, state = env.reset(next(keys))
    for step in range(5):
        _, state, _, terminated, truncated, _ = env.step(
            next(keys), state, jnp.int32(0)
        )
        assert not bool(terminated)
        assert bool(truncated) == (step == 4)
