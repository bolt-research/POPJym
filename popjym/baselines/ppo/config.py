"""PPO hyperparameters and sequence-minibatch validation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PPOConfig:
    env_id: str = "RepeatFirstEasy"
    memory: str = "GRU"
    seed: int = 0
    total_timesteps: int = 1_048_576
    num_envs: int = 32
    num_steps: int = 128
    num_minibatches: int = 4
    update_epochs: int = 4
    hidden_size: int = 64
    num_layers: int = 1
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5

    def __post_init__(self):
        for name in (
            "num_envs",
            "num_steps",
            "num_minibatches",
            "update_epochs",
            "total_timesteps",
            "num_layers",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.num_envs % self.num_minibatches:
            raise ValueError(
                "num_envs must be divisible by num_minibatches (whole sequences are minibatched)"
            )
        if self.total_timesteps % (self.num_envs * self.num_steps):
            raise ValueError(
                "total_timesteps must be divisible by num_envs * num_steps"
            )
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be in [0, 1]")
        if self.learning_rate <= 0 or self.clip_eps <= 0 or self.max_grad_norm <= 0:
            raise ValueError(
                "learning_rate, clip_eps and max_grad_norm must be positive"
            )

    @property
    def num_updates(self):
        return self.total_timesteps // (self.num_envs * self.num_steps)
