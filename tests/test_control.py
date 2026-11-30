import jax
import jax.numpy as jnp
import numpy as np
import pytest

from popjym import envs
from popjym.envs.position_only_cartpole import PositionOnlyCartPole
from popjym.envs.position_only_pendulum import PositionOnlyPendulum
from popjym.envs.velocity_only_cartpole import VelocityOnlyCartPole


def test_partial_observation_definitions():
    key = jax.random.key(9)
    position_obs, position_state = PositionOnlyCartPole().reset(key)
    velocity = VelocityOnlyCartPole()
    velocity_obs, velocity_state = jax.jit(velocity.reset)(key)
    np.testing.assert_array_equal(position_obs, position_state.physical[::2].astype(jnp.float32))
    np.testing.assert_array_equal(velocity_obs, velocity_state.physical[::2].astype(jnp.float32))
    obs, velocity_state, *_ = jax.jit(velocity.step)(key, velocity_state, 1)
    np.testing.assert_array_equal(obs, velocity_state.physical[1::2].astype(jnp.float32))
    assert velocity_state.physical.dtype == np.float64
    assert velocity.get_state(velocity_state).dtype == obs.dtype == np.float32

    obs, state = PositionOnlyPendulum().reset(key)
    expected = np.array([np.cos(state.physical[0]), np.sin(state.physical[0])])
    np.testing.assert_allclose(obs, expected, rtol=1e-6)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_cartpole_terminates_from_unrounded_position(sign):
    env = PositionOnlyCartPole()
    key = jax.random.key(7)
    _, state = env.reset(key)
    # One Euler step crosses the boundary by less than one float32 ULP.
    state = state._replace(
        physical=jnp.array([sign * env.x_threshold, sign * 1e-6, 0.0, 0.0])
    )
    obs, state, reward, terminated, truncated, _ = jax.jit(env.step)(key, state, 1)
    assert terminated and env.is_terminated(state) and not truncated
    assert abs(obs[0]) == np.float32(env.x_threshold)
    assert reward == np.float32(1 / env.max_episode_length)


@pytest.mark.parametrize("action_dtype", [np.float32, np.float64])
def test_pendulum_precision_over_a_complete_episode(action_dtype):
    reference = pytest.importorskip("popgym.envs").PositionOnlyPendulumEasy()
    env = PositionOnlyPendulum()
    initial_obs, _ = reference.reset(seed=1)
    key = jax.random.key(1)
    _, state = env.reset(key)
    state = state._replace(
        physical=jnp.asarray(reference.state), last_obs=jnp.asarray(initial_obs)
    )
    actions = np.random.default_rng(11).uniform(-2, 2, (env.max_episode_length, 1))
    actions = actions.astype(action_dtype)

    def advance(state, action):
        obs, state, reward, term, trunc, _ = env.step(key, state, action)
        return state, (obs, env.get_state(state), reward, term, trunc)

    final, actual = jax.jit(lambda s, a: jax.lax.scan(advance, s, a))(state, actions)
    expected = []
    for action in actions:
        obs, reward, term, trunc, _ = reference.step(action)
        expected.append((obs, reference.get_state(), reward, term, trunc))
    for measured, original in zip(actual, zip(*expected)):
        np.testing.assert_allclose(measured, original, rtol=1e-6, atol=1e-7)
    assert actual[0].dtype == actual[1].dtype == np.float32
    assert final.physical.dtype == np.float64
    np.testing.assert_allclose(final.physical, reference.state, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    "name",
    ["PositionOnlyCartPoleEasy", "VelocityOnlyCartPoleEasy", "NoisyPositionOnlyCartPole"],
)
def test_cartpole_custom_reset_and_sutton_barto_rewards(name):
    reference_cls = getattr(pytest.importorskip("popgym.envs"), name)
    kwargs = dict(max_episode_length=100, sutton_barto_reward=True)
    reference = reference_cls(**kwargs)
    env = getattr(envs, name)(**kwargs)
    options = {"low": 0.03, "high": 0.03}
    key = jax.random.key(0)
    reference.reset(seed=0, options=options)
    _, state = jax.jit(env.reset)(key, options=options)
    np.testing.assert_array_equal(state.physical, reference.state)
    step = jax.jit(env.step)
    for _ in range(env.max_episode_length):
        _, expected, term, trunc, _ = reference.step(1)
        _, state, reward, ended, limited, _ = step(key, state, 1)
        assert bool(ended) == term and bool(limited) == trunc
        assert reward == np.float32(expected)
        if term:
            assert reward > 0
            break
        assert reward == -1
    else:
        pytest.fail("CartPole did not fall")


@pytest.mark.parametrize("scale", [0.0, [0.01, 0.0]])
def test_noisy_cartpole_clips_observations_for_custom_initial_state(scale):
    reference_cls = pytest.importorskip("popgym.envs").NoisyPositionOnlyCartPole
    reference = reference_cls(noise_sigma=scale)
    env = envs.NoisyPositionOnlyCartPole(noise_sigma=scale)
    options = {"low": 6.0, "high": 6.0}
    expected, _ = reference.reset(seed=0, options=options)
    obs, state = jax.jit(env.reset)(jax.random.key(0), options=options)
    np.testing.assert_array_equal(obs, expected)
    np.testing.assert_array_equal(state.physical, reference.state)


@pytest.mark.parametrize("name", ["PositionOnlyPendulumEasy", "NoisyPositionOnlyPendulum"])
def test_pendulum_accepts_upstream_gravity_and_reset_bounds(name):
    reference_cls = getattr(pytest.importorskip("popgym.envs"), name)
    reference = reference_cls(g=1.25)
    env = getattr(envs, name)(g=1.25)
    options = {"x_init": 0.0, "y_init": 0.0}
    key = jax.random.key(0)
    reference.reset(seed=0, options=options)
    _, state = jax.jit(env.reset)(key, options=options)
    np.testing.assert_array_equal(state.physical, reference.state)
    step = jax.jit(env.step)
    action = np.array([1.75], dtype=np.float32)
    for _ in range(20):
        _, expected, term, trunc, _ = reference.step(action)
        _, state, reward, ended, limited, _ = step(key, state, action)
        np.testing.assert_allclose(state.physical, reference.state, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(reward, expected, rtol=1e-7)
        assert bool(ended) == term and bool(limited) == trunc
