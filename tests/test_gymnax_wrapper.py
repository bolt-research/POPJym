import jax
import pytest

import popgym_jax
from popgym_jax.envs.multiarmed_bandit import MultiarmedBandit
from popgym_jax.wrappers import GymnaxWrapper


@pytest.mark.parametrize("env_id", sorted(popgym_jax.ENV_REGISTRY))
def test_gymnax_api_jits_for_every_registered_environment(env_id):
    env, env_params = popgym_jax.make_gymnax(env_id)
    reset_key, action_key, step_key = jax.random.split(jax.random.key(11), 3)

    observation, state = env.reset(reset_key, env_params)
    action = env.action_space(env_params).sample(action_key)
    observation, state, reward, done, info = env.step(
        step_key, state, action, env_params
    )

    jax.block_until_ready(reward)
    assert env.name == env_id
    assert env.default_params == env_params
    assert bool(env.observation_space(env_params).contains(observation))
    assert reward.shape == ()
    assert done.shape == ()
    assert set(("terminated", "truncated")) <= info.keys()


def test_gymnax_step_auto_resets_and_preserves_done_reason():
    env = GymnaxWrapper(MultiarmedBandit(num_bandits=3, episode_length=1))
    params = env.default_params
    reset_key, action_key, step_key = jax.random.split(jax.random.key(12), 3)
    _, state = env.reset(reset_key, params)
    action = env.sample_action(action_key, params)

    _, state, _, done, info = env.step(step_key, state, action, params)

    assert bool(done)
    assert not bool(info["terminated"])
    assert bool(info["truncated"])
    assert int(state.num_steps) == 0


def test_gymnax_reset_supports_vmap():
    env, params = popgym_jax.make_gymnax("MultiarmedBanditEasy")
    keys = jax.random.split(jax.random.key(13), 8)

    observations, states = jax.vmap(env.reset, in_axes=(0, None))(keys, params)

    assert observations.shape == (8,)
    assert states.bandits.shape == (8, 10)
    assert states.num_steps.shape == (8,)
