"""Convenience construction by environment class name."""

from popgym_jax.envs import ALL, ENV_REGISTRY
from popgym_jax.wrappers import GymnaxWrapper


def make(env_id: str, **kwargs):
    """Construct a native environment by its class-name ID."""

    try:
        env_cls = ENV_REGISTRY[env_id]
    except KeyError as exc:
        choices = ", ".join(sorted(ENV_REGISTRY))
        raise KeyError(f"Unknown environment {env_id!r}. Available: {choices}") from exc
    return env_cls(**kwargs)


def make_gymnax(env_id: str, **kwargs):
    """Construct a Gymnax-compatible environment and its default parameters."""

    env = GymnaxWrapper(make(env_id, **kwargs))
    return env, env.default_params


registered_envs = tuple(sorted(ENV_REGISTRY))


__all__ = ["ALL", "ENV_REGISTRY", "make", "make_gymnax", "registered_envs"]
