"""A partially observable CartPole exposing velocities but not positions."""

from popgym_jax.envs.position_only_cartpole import _CartPole


class VelocityOnlyCartPole(_CartPole):
    def __init__(self, max_episode_length: int = 200):
        super().__init__(max_episode_length=max_episode_length, observable="velocity")


class VelocityOnlyCartPoleEasy(VelocityOnlyCartPole):
    pass


class VelocityOnlyCartPoleMedium(VelocityOnlyCartPole):
    def __init__(self):
        super().__init__(max_episode_length=400)


class VelocityOnlyCartPoleHard(VelocityOnlyCartPole):
    def __init__(self):
        super().__init__(max_episode_length=600)
