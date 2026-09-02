"""Small JAX-native space objects used by the environments.

These classes intentionally implement only the operations needed by an
environment package: sampling and membership checks.  They do not depend on
Gymnasium and all samples are JAX arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

Array = jax.Array


@dataclass(frozen=True)
class Discrete:
    n: int
    dtype: Any = jnp.int32

    @property
    def shape(self) -> tuple[()]:
        return ()

    def sample(self, key: Array) -> Array:
        return jax.random.randint(key, (), 0, self.n, dtype=self.dtype)

    def contains(self, value: Any) -> Array:
        value = jnp.asarray(value)
        return (value.shape == ()) & (value >= 0) & (value < self.n)


@dataclass(frozen=True)
class MultiDiscrete:
    nvec: tuple[int, ...]
    dtype: Any = jnp.int32

    @property
    def shape(self) -> tuple[int, ...]:
        return (len(self.nvec),)

    def sample(self, key: Array) -> Array:
        return jax.random.randint(
            key,
            self.shape,
            minval=0,
            maxval=jnp.asarray(self.nvec, dtype=self.dtype),
            dtype=self.dtype,
        )

    def contains(self, value: Any) -> Array:
        value = jnp.asarray(value)
        limits = jnp.asarray(self.nvec)
        return (value.shape == self.shape) & jnp.all(value >= 0) & jnp.all(value < limits)


@dataclass(frozen=True)
class Box:
    low: float
    high: float
    shape: tuple[int, ...]
    dtype: Any = jnp.float32

    def sample(self, key: Array) -> Array:
        return jax.random.uniform(
            key, self.shape, minval=self.low, maxval=self.high, dtype=self.dtype
        )

    def contains(self, value: Any) -> Array:
        value = jnp.asarray(value)
        return (
            (value.shape == self.shape)
            & jnp.all(value >= self.low)
            & jnp.all(value <= self.high)
        )


@dataclass(frozen=True)
class TupleSpace:
    spaces: tuple[Any, ...]

    def sample(self, key: Array) -> tuple[Array, ...]:
        keys = jax.random.split(key, len(self.spaces))
        return tuple(space.sample(subkey) for space, subkey in zip(self.spaces, keys))

    def contains(self, value: Any) -> Array:
        if not isinstance(value, tuple) or len(value) != len(self.spaces):
            return jnp.bool_(False)
        return jnp.all(jnp.stack([space.contains(item) for space, item in zip(self.spaces, value)]))
