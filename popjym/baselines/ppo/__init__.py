"""Public recurrent PPO API, retaining the original import paths."""

from popjym.baselines.ppo.config import PPOConfig
from popjym.baselines.ppo.trainer import PPO
from popjym.baselines.ppo.state import RunnerState, TrainState, Transition
from popjym.baselines.ppo.advantages import compute_gae
from popjym.baselines.evaluation import evaluate

__all__ = [
    "PPO",
    "PPOConfig",
    "RunnerState",
    "TrainState",
    "Transition",
    "compute_gae",
    "evaluate",
]
