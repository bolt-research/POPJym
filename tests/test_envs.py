import jax
import pytest

import popjym
from popjym import envs


def test_registration_groups_have_expected_sizes():
    assert len(envs.ALL_BASE) == 16
    assert len(envs.ALL_EASY) == 16
    assert len(envs.ALL_MEDIUM) == 16
    assert len(envs.ALL_HARD) == 16
    assert len(envs.ALL) == 48
    assert len(popjym.ENV_REGISTRY) == 48
    assert "LabyrinthEscapeEasy" in popjym.ENV_REGISTRY
    assert "VelocityOnlyCartPoleEasy" in popjym.ENV_REGISTRY
    assert all(
        env_id == env_cls.__name__ for env_id, env_cls in popjym.ENV_REGISTRY.items()
    )


@pytest.mark.parametrize("env_id", sorted(popjym.ENV_REGISTRY))
def test_every_registered_environment_resets_steps_and_jits(env_id):
    env = popjym.make(env_id)
    reset_key, action_key, step_key = jax.random.split(jax.random.key(7), 3)
    obs, state = jax.jit(env.reset)(reset_key)
    assert bool(env.observation_space.contains(obs))
    action = env.sample_action(action_key)
    assert bool(env.action_space.contains(action))
    obs, state, reward, terminated, truncated, info = jax.jit(env.step)(
        step_key, state, action
    )
    jax.block_until_ready(reward)
    assert bool(env.observation_space.contains(obs))
    assert reward.shape == ()
    assert terminated.shape == ()
    assert truncated.shape == ()
    assert isinstance(info, dict)


def test_unknown_environment_has_useful_error():
    with pytest.raises(KeyError, match="Available"):
        popjym.make("missing")


def test_upstream_gymnasium_ids_are_not_registered():
    with pytest.raises(KeyError, match="Available"):
        popjym.make("popgym-LabyrinthEscapeEasy-v0")


@pytest.mark.parametrize("env_id", sorted(popjym.ENV_REGISTRY))
def test_state_observation_and_metadata_contract(env_id):
    env = popjym.make(env_id)
    assert env.name == env_id
    assert env.unwrapped is env
    assert env.observation_size > 0 and env.num_actions > 0
    key = jax.random.key(98)
    observation, state = jax.jit(env.reset)(key)
    for _ in range(3):
        assert bool(jax.jit(env.state_space.contains)(jax.jit(env.get_state)(state)))
        leaves = jax.tree.leaves(
            jax.tree.map(lambda a, b: (a == b).all(), observation, env.last_observation(state))
        )
        assert all(bool(x) for x in leaves)
        key, action_key, step_key = jax.random.split(key, 3)
        observation, state, _, term, trunc, _ = jax.jit(env.step)(
            step_key, state, env.sample_action(action_key)
        )
        assert bool(env.is_terminated(state)) == bool(term)
        assert bool(env.is_truncated(state)) == bool(trunc)
        assert float(env.discount(state)) == float(~term)
        if bool(term | trunc):
            break
