"""Pure JAX, JIT-compatible POPGym environments."""

from popgym_jax import envs
from popgym_jax.core import Box, Discrete, MultiDiscrete, POPGymEnv, TupleSpace
from popgym_jax.registry import ALL, ENV_REGISTRY, make, make_gymnax, registered_envs
from popgym_jax.wrappers import EnvParams, GymnaxWrapper

__version__ = "0.1.0"

__all__ = [
    "ALL",
    "ENV_REGISTRY",
    "Box",
    "Discrete",
    "EnvParams",
    "GymnaxWrapper",
    "MultiDiscrete",
    "POPGymEnv",
    "TupleSpace",
    "envs",
    "make",
    "make_gymnax",
    "registered_envs",
]
