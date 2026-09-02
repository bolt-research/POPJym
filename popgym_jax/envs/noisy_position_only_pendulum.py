"""Position-only Pendulum with Gaussian observation noise."""

from popgym_jax.envs.position_only_pendulum import PositionOnlyPendulum


class NoisyPositionOnlyPendulum(PositionOnlyPendulum):
    def __init__(self, noise_sigma: float = 0.1, max_episode_length: int = 200):
        super().__init__(max_episode_length=max_episode_length, noise_sigma=noise_sigma)


class NoisyPositionOnlyPendulumEasy(NoisyPositionOnlyPendulum):
    pass


class NoisyPositionOnlyPendulumMedium(NoisyPositionOnlyPendulum):
    def __init__(self):
        super().__init__(noise_sigma=0.2)


class NoisyPositionOnlyPendulumHard(NoisyPositionOnlyPendulum):
    def __init__(self):
        super().__init__(noise_sigma=0.3)
