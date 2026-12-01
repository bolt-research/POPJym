import jax
import jax.numpy as jnp
import pytest

import popjym
from popjym import envs


def test_registry_contains_all_three_difficulties_for_each_family():
    assert len(envs.ALL_BASE) == 16
    for difficulty, group in (
        ("Easy", envs.ALL_EASY),
        ("Medium", envs.ALL_MEDIUM),
        ("Hard", envs.ALL_HARD),
    ):
        names = {base.__name__ + difficulty for base in envs.ALL_BASE}
        assert {cls.__name__ for cls in group} == names
        assert names <= popjym.ENV_REGISTRY.keys()
    assert len(popjym.ENV_REGISTRY) == 48


def test_upstream_gymnasium_ids_are_not_registered():
    with pytest.raises(KeyError, match="Available"):
        popjym.make("popgym-LabyrinthEscapeEasy-v0")


@pytest.mark.parametrize("env_id", popjym.registered_envs)
def test_registered_environment_contract_under_jit(env_id):
    env = popjym.make(env_id)
    assert env.name == env_id
    assert env.unwrapped is env
    assert env.observation_size > 0 and env.num_actions > 0
    step = jax.jit(env.step)
    get_state = jax.jit(env.get_state)
    contains_state = jax.jit(env.state_space.contains)

    def check_observation_and_state(obs, state):
        assert env.observation_space.contains(obs)
        assert contains_state(get_state(state))
        matches = jax.tree.map(jnp.array_equal, obs, env.last_observation(state))
        assert all(jax.tree.leaves(matches))

    reset_key, key = jax.random.split(jax.random.key(98))
    obs, state = jax.jit(env.reset)(reset_key)
    check_observation_and_state(obs, state)
    for _ in range(3):
        key, action_key, step_key = jax.random.split(key, 3)
        action = env.sample_action(action_key)
        assert env.action_space.contains(action)
        obs, state, reward, term, trunc, info = step(step_key, state, action)
        check_observation_and_state(obs, state)
        assert reward.shape == term.shape == trunc.shape == ()
        assert isinstance(info, dict)
        assert bool(env.is_terminated(state)) == bool(term)
        assert bool(env.is_truncated(state)) == bool(trunc)
        assert float(env.discount(state)) == float(~term)
        if bool(term | trunc):
            break
