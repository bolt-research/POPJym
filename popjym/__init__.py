"""POPJym: JIT-compatible POPGym environments implemented in JAX."""

from popjym import envs
from popjym.core import Box, Discrete, MultiDiscrete, POPJymEnv, TupleSpace
from popjym.envs import ALL
from popjym.registry import ENV_REGISTRY, make, make_gymnax, registered_envs
from popjym.wrappers import EnvParams, GymnaxWrapper

__version__ = "0.1.0"

__all__ = [
    "ALL",
    "ENV_REGISTRY",
    "Box",
    "Discrete",
    "EnvParams",
    "GymnaxWrapper",
    "MultiDiscrete",
    "POPJymEnv",
    "TupleSpace",
    "envs",
    "make",
    "make_gymnax",
    "registered_envs",
]
