import jax.numpy as jnp
import numpy as np

from popgym_jax.envs.battleship import Battleship
from tests.base_env_test import key_stream


def test_all_hits_returns_one():
    env = Battleship()
    keys = key_stream()
    _, state = env.reset(next(keys))
    ship_positions = np.argwhere(np.asarray(state.board))
    total = 0.0
    for index, action in enumerate(ship_positions):
        _, state, reward, terminated, truncated, _ = env.step(
            next(keys), state, jnp.asarray(action)
        )
        total += float(reward)
        assert bool(terminated) == (index == len(ship_positions) - 1)
        assert not bool(truncated)
    assert len(ship_positions) == env.needed_hits
    assert np.isclose(total, 1.0)
