"""Position-only CartPole with Gaussian observation noise."""

from popjym.envs.position_only_cartpole import PositionOnlyCartPole


class NoisyPositionOnlyCartPole(PositionOnlyCartPole):
    # POPGym clips noisy observations even when the requested noise scale is zero.
    _noisy_observations = True

    def __init__(
        self, noise_sigma: float = 0.1, max_episode_length: int = 200, *,
        sutton_barto_reward: bool = False,
    ):
        super().__init__(
            max_episode_length=max_episode_length,
            noise_sigma=noise_sigma,
            sutton_barto_reward=sutton_barto_reward,
        )


class NoisyPositionOnlyCartPoleEasy(NoisyPositionOnlyCartPole):
    def __init__(self):
        super().__init__(noise_sigma=0.1)


class NoisyPositionOnlyCartPoleMedium(NoisyPositionOnlyCartPole):
    def __init__(self):
        super().__init__(noise_sigma=0.2)


class NoisyPositionOnlyCartPoleHard(NoisyPositionOnlyCartPole):
    def __init__(self):
        super().__init__(noise_sigma=0.3)
