"""Environment construction by class name."""

from popjym.envs import ALL
from popjym.wrappers import GymnaxWrapper

ENV_REGISTRY = {env_cls.__name__: env_cls for env_cls in ALL}


def make(env_id: str, **kwargs):
    """Construct a native environment by its class-name ID."""

    try:
        env_cls = ENV_REGISTRY[env_id]
    except KeyError as exc:
        choices = ", ".join(sorted(ENV_REGISTRY))
        raise KeyError(f"Unknown environment {env_id!r}. Available: {choices}") from exc
    return env_cls(**kwargs)


def make_gymnax(env_id: str, *, api_version: str = "legacy", **kwargs):
    """Construct a Gymnax-compatible environment and its default parameters."""

    env = GymnaxWrapper(make(env_id, **kwargs), api_version=api_version)
    return env, env.default_params


registered_envs = tuple(sorted(ENV_REGISTRY))


__all__ = ["ENV_REGISTRY", "make", "make_gymnax", "registered_envs"]
