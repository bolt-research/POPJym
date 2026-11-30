import jax
import pytest

import popjym
from popjym.envs.multiarmed_bandit import MultiarmedBandit
from popjym.wrappers import GymnaxWrapper


@pytest.mark.parametrize("env_id", sorted(popjym.ENV_REGISTRY))
def test_gymnax_api_jits_for_every_registered_environment(env_id):
    env, env_params = popjym.make_gymnax(env_id)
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
    env, params = popjym.make_gymnax("MultiarmedBanditEasy")
    keys = jax.random.split(jax.random.key(13), 8)

    observations, states = jax.vmap(env.reset, in_axes=(0, None))(keys, params)

    assert observations.shape == (8,)
    assert states.bandits.shape == (8, 10)
    assert states.num_steps.shape == (8,)


def test_concentration_board_after_a_repeated_flip():
    env, params = popjym.make_gymnax("ConcentrationEasy")
    key = jax.random.key(0)
    face_down, state = env.reset(key, params)
    _, state, *_ = env.step(key, state, 0, params)
    shown, state, *_ = env.step(key, state, 0, params)
    assert shown[0] != face_down[0]
    assert (env.get_obs(state, params) == face_down).all()
    assert (env.observe(key, state, 0, params) == shown).all()


def test_custom_limit_and_final_observation():
    env, params = popjym.make_gymnax("RepeatFirstEasy")
    params = params.replace(max_steps_in_episode=1)
    _, state = env.reset(jax.random.key(1), params)
    _, raw_state, _, done, info = env.step_env(jax.random.key(2), state, 0, params)
    assert bool(done) and bool(info["truncated"]) and not bool(info["terminated"])
    assert bool(env.is_terminal(raw_state, params))
    obs, state, _, done, info = env.step(jax.random.key(2), state, 0, params)
    assert bool(done) and int(env.elapsed_steps(state)) == 0
    assert bool(env.state_space(params).contains(env.get_state(state, params)))
    assert "final_observation" in info and float(info["discount"]) == 1.0
    assert bool((env.get_obs(state, params) == obs).all())


def test_gymnax_v1_six_values_and_natural_terminal_helper():
    env, params = popjym.make_gymnax("MultiarmedBanditEasy", api_version="v1")
    params = params.replace(max_steps_in_episode=1)
    _, state = env.reset(jax.random.key(1), params)
    _, raw_state, _, term, info = env.step_env(jax.random.key(2), state, 0, params)
    assert not bool(term) and bool(info["truncated"])
    assert not bool(env.is_terminal(raw_state, params))
    assert bool(env.is_truncated(raw_state, params))
    _, state, _, term, trunc, info = env.step(jax.random.key(2), state, 0, params)
    assert not bool(term) and bool(trunc)
    assert int(state.num_steps) == 0
