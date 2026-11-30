import jax
import jax.numpy as jnp
import pytest

from popjym import envs


REPRESENTATIVE_ENVS = [
    envs.Autoencode,
    envs.RepeatPrevious,
    envs.RepeatFirst,
    envs.CountRecall,
    envs.PositionOnlyCartPole,
    envs.VelocityOnlyCartPole,
    envs.NoisyPositionOnlyCartPole,
    envs.PositionOnlyPendulum,
    envs.NoisyPositionOnlyPendulum,
    envs.MultiarmedBandit,
    envs.HigherLower,
    envs.Battleship,
    envs.Concentration,
    envs.MineSweeper,
    envs.LabyrinthEscape,
    envs.LabyrinthExplore,
]


@pytest.mark.parametrize("env_cls", REPRESENTATIVE_ENVS)
def test_reset_and_step_compile(env_cls):
    env = env_cls()
    reset_key, action_key, step_key = jax.random.split(jax.random.key(0), 3)
    obs, state = jax.jit(env.reset)(reset_key)
    action = env.sample_action(action_key)
    result = jax.jit(env.step)(step_key, state, action)
    jax.block_until_ready(result[2])


@pytest.mark.parametrize("env_cls", REPRESENTATIVE_ENVS)
def test_reset_and_step_are_vmappable(env_cls):
    env = env_cls()
    batch_size = 3
    keys = jax.random.split(jax.random.key(1), batch_size * 3).reshape(batch_size, 3)
    _, states = jax.jit(jax.vmap(env.reset))(keys[:, 0])
    actions = jax.vmap(env.sample_action)(keys[:, 1])
    result = jax.jit(jax.vmap(env.step))(keys[:, 2], states, actions)
    rewards, terminated, truncated = result[2:5]
    assert rewards.shape == (batch_size,)
    assert terminated.shape == (batch_size,)
    assert truncated.shape == (batch_size,)
    assert rewards.dtype == jnp.float32


@pytest.mark.parametrize("env_cls", REPRESENTATIVE_ENVS)
def test_reset_is_deterministic_for_a_key(env_cls):
    env = env_cls()
    key = jax.random.key(42)
    first = env.reset(key)
    second = env.reset(key)
    equal_leaves = jax.tree.map(lambda a, b: jnp.array_equal(a, b), first, second)
    assert all(bool(x) for x in jax.tree.leaves(equal_leaves))


@pytest.mark.parametrize("env_cls", [envs.BattleshipEasy, envs.LabyrinthEscapeEasy])
def test_seeded_board_is_independent_of_control_precision(env_cls):
    reset = jax.jit(env_cls().reset)
    key = jax.random.key(141)
    with jax.experimental.enable_x64(False):
        single = reset(key)
    with jax.experimental.enable_x64(True):
        double = reset(key)
    assert all(jax.tree.leaves(jax.tree.map(jnp.array_equal, single, double)))
