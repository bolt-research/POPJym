"""A partially observable CartPole exposing velocities but not positions."""

from popjym.envs.position_only_cartpole import _CartPole


class VelocityOnlyCartPole(_CartPole):
    def __init__(self, max_episode_length: int = 200, *, sutton_barto_reward: bool = False):
        super().__init__(
            max_episode_length=max_episode_length,
            observable="velocity",
            sutton_barto_reward=sutton_barto_reward,
        )


class VelocityOnlyCartPoleEasy(VelocityOnlyCartPole):
    pass


class VelocityOnlyCartPoleMedium(VelocityOnlyCartPole):
    def __init__(self, *args, **kwargs):
        super().__init__(max_episode_length=400)


class VelocityOnlyCartPoleHard(VelocityOnlyCartPole):
    def __init__(self, *args, **kwargs):
        super().__init__(max_episode_length=600)
