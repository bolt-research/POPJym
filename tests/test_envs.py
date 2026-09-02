import jax
import pytest

import popgym_jax
from popgym_jax import envs


def test_registration_groups_match_upstream_shape():
    assert len(envs.ALL_BASE) == 16
    assert len(envs.ALL_EASY) == 16
    assert len(envs.ALL_MEDIUM) == 16
    assert len(envs.ALL_HARD) == 16
    assert len(envs.ALL) == 48
    assert len(popgym_jax.ENV_REGISTRY) == 48
    assert "LabyrinthEscapeEasy" in popgym_jax.ENV_REGISTRY
    assert "VelocityOnlyCartPoleEasy" in popgym_jax.ENV_REGISTRY
    assert all(
        env_id == env_cls.__name__
        for env_id, env_cls in popgym_jax.ENV_REGISTRY.items()
    )


@pytest.mark.parametrize("env_id", sorted(popgym_jax.ENV_REGISTRY))
def test_every_registered_environment_resets_steps_and_jits(env_id):
    env = popgym_jax.make(env_id)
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
        popgym_jax.make("missing")


def test_upstream_gymnasium_ids_are_not_registered():
    with pytest.raises(KeyError, match="Available"):
        popgym_jax.make("popgym-LabyrinthEscapeEasy-v0")
