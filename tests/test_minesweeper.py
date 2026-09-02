import jax.numpy as jnp
import numpy as np

from popgym_jax.envs.minesweeper import MineSweeper
from tests.base_env_test import key_stream


def test_all_clear_squares_returns_one():
    env = MineSweeper()
    keys = key_stream()
    _, state = env.reset(next(keys))
    clear_positions = np.argwhere(np.asarray(state.hidden_grid) == env.CLEAR)
    total = 0.0
    for index, action in enumerate(clear_positions):
        _, state, reward, terminated, truncated, _ = env.step(
            next(keys), state, jnp.asarray(action)
        )
        total += float(reward)
        assert bool(terminated) == (index == len(clear_positions) - 1)
        assert not bool(truncated)
    assert np.isclose(total, 1.0)
