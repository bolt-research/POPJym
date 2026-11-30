"""Position-only Pendulum with Gaussian observation noise."""

from popjym.envs.position_only_pendulum import PositionOnlyPendulum


class NoisyPositionOnlyPendulum(PositionOnlyPendulum):
    def __init__(
        self, noise_sigma: float = 0.1, max_episode_length: int = 200, *, g: float = 10.0
    ):
        super().__init__(
            max_episode_length=max_episode_length, noise_sigma=noise_sigma, g=g
        )


class NoisyPositionOnlyPendulumEasy(NoisyPositionOnlyPendulum):
    def __init__(self):
        super().__init__(noise_sigma=0.1)


class NoisyPositionOnlyPendulumMedium(NoisyPositionOnlyPendulum):
    def __init__(self):
        super().__init__(noise_sigma=0.2)


class NoisyPositionOnlyPendulumHard(NoisyPositionOnlyPendulum):
    def __init__(self):
        super().__init__(noise_sigma=0.3)
