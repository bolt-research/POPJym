"""POPJym: JIT-compatible POPGym environments implemented in JAX."""

from popjym import envs
from popjym.core import (
    Box,
    Discrete,
    MultiBinary,
    MultiDiscrete,
    POPJymEnv,
    Space,
    TupleSpace,
    Observability,
    flatdim,
    flatten,
)
from popjym.envs import ALL
from popjym.registry import ENV_REGISTRY, make, make_gymnax, registered_envs
from popjym.wrappers import EnvParams, GymnaxWrapper

__version__ = "0.1.0.post1"

__all__ = [
    "ALL",
    "ENV_REGISTRY",
    "Box",
    "Discrete",
    "EnvParams",
    "GymnaxWrapper",
    "MultiDiscrete",
    "MultiBinary",
    "Space",
    "Observability",
    "flatdim",
    "flatten",
    "POPJymEnv",
    "TupleSpace",
    "envs",
    "make",
    "make_gymnax",
    "registered_envs",
]
