"""Position-only CartPole with Gaussian observation noise."""

from popgym_jax.envs.position_only_cartpole import PositionOnlyCartPole


class NoisyPositionOnlyCartPole(PositionOnlyCartPole):
    def __init__(self, noise_sigma: float = 0.1, max_episode_length: int = 200):
        super().__init__(
            max_episode_length=max_episode_length, noise_sigma=noise_sigma
        )


class NoisyPositionOnlyCartPoleEasy(NoisyPositionOnlyCartPole):
    pass


class NoisyPositionOnlyCartPoleMedium(NoisyPositionOnlyCartPole):
    def __init__(self):
        super().__init__(noise_sigma=0.2)


class NoisyPositionOnlyCartPoleHard(NoisyPositionOnlyCartPole):
    def __init__(self):
        super().__init__(noise_sigma=0.3)
