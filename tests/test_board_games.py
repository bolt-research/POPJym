import jax.numpy as jnp
import numpy as np
import pytest

from popjym.envs.battleship import Battleship
from popjym.envs.minesweeper import MineSweeper
from tests.base_env_test import key_stream


@pytest.mark.parametrize("env_cls", [Battleship, MineSweeper])
def test_perfect_episode_returns_one(env_cls):
    env = env_cls()
    keys = key_stream()
    _, state = env.reset(next(keys))
    if isinstance(env, Battleship):
        targets = np.argwhere(state.board)
        assert len(targets) == env.needed_hits
    else:
        targets = np.argwhere(state.hidden_grid == env.CLEAR)

    total = 0.0
    for index, action in enumerate(targets):
        _, state, reward, terminated, truncated, _ = env.step(
            next(keys), state, jnp.asarray(action)
        )
        total += float(reward)
        assert bool(terminated) == (index == len(targets) - 1)
        assert not bool(truncated)
    assert np.isclose(total, 1.0)
