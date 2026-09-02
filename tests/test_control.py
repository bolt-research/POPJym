import jax
import numpy as np

from popgym_jax.envs.position_only_cartpole import PositionOnlyCartPole
from popgym_jax.envs.position_only_pendulum import PositionOnlyPendulum
from popgym_jax.envs.velocity_only_cartpole import VelocityOnlyCartPole


def test_partial_observation_definitions():
    key = jax.random.key(9)
    position_obs, position_state = PositionOnlyCartPole().reset(key)
    velocity_obs, velocity_state = VelocityOnlyCartPole().reset(key)
    np.testing.assert_allclose(position_obs, np.asarray(position_state.physical)[[0, 2]])
    np.testing.assert_allclose(velocity_obs, np.asarray(velocity_state.physical)[[1, 3]])

    obs, state = PositionOnlyPendulum().reset(key)
    expected = np.array([np.cos(state.physical[0]), np.sin(state.physical[0])])
    np.testing.assert_allclose(obs, expected, rtol=1e-6)
