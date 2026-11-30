"""JAX-native spaces and categorical flattening, without a Gym dependency."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


class Space:
    """Static specification with pure, JIT/vmap-compatible operations."""

    def sample(self, key):
        raise NotImplementedError

    def contains(self, value):
        raise NotImplementedError

    @property
    def flat_dim(self):
        return flatdim(self)

    def flatten(self, value):
        return flatten(self, value)


@dataclass(frozen=True)
class Discrete(Space):
    n: int
    dtype: Any = jnp.int32

    def __post_init__(self):
        if not isinstance(self.n, (int, np.integer)) or self.n <= 0:
            raise ValueError("n must be a positive integer")
        if not np.issubdtype(self.dtype, np.integer):
            raise ValueError("Discrete requires an integer dtype")

    @property
    def shape(self):
        return ()

    def sample(self, key):
        return jax.random.randint(key, (), 0, self.n, dtype=self.dtype)

    def contains(self, value):
        value = jnp.asarray(value)
        if value.shape != () or not jnp.issubdtype(value.dtype, jnp.integer):
            return jnp.bool_(False)
        return (value >= 0) & (value < self.n)


@dataclass(frozen=True, eq=False)
class MultiDiscrete(Space):
    nvec: Any
    dtype: Any = jnp.int32

    def __post_init__(self):
        nvec = np.asarray(self.nvec)
        if not np.issubdtype(nvec.dtype, np.integer) or np.any(nvec <= 0):
            raise ValueError("nvec must contain positive integers")
        if not np.issubdtype(self.dtype, np.integer):
            raise ValueError("MultiDiscrete requires an integer dtype")
        nvec = np.array(nvec, dtype=self.dtype, copy=True)
        nvec.flags.writeable = False
        object.__setattr__(self, "nvec", nvec)

    @property
    def shape(self):
        return self.nvec.shape

    def sample(self, key):
        return jax.random.randint(
            key, self.shape, 0, jnp.asarray(self.nvec), dtype=self.dtype
        )

    def contains(self, value):
        value = jnp.asarray(value)
        if value.shape != self.shape or not jnp.issubdtype(value.dtype, jnp.integer):
            return jnp.bool_(False)
        return jnp.all((value >= 0) & (value < jnp.asarray(self.nvec)))


@dataclass(frozen=True)
class MultiBinary(Space):
    n: int | tuple[int, ...]
    dtype: Any = jnp.int8

    def __post_init__(self):
        if any(d <= 0 for d in self.shape):
            raise ValueError("MultiBinary dimensions must be positive")

    @property
    def shape(self):
        return (self.n,) if isinstance(self.n, int) else tuple(self.n)

    def sample(self, key):
        return jax.random.bernoulli(key, shape=self.shape).astype(self.dtype)

    def contains(self, value):
        value = jnp.asarray(value)
        if value.shape != self.shape:
            return jnp.bool_(False)
        return jnp.all((value == 0) | (value == 1))


@dataclass(frozen=True, eq=False)
class Box(Space):
    low: Any
    high: Any
    shape: tuple[int, ...] | None = None
    dtype: Any = jnp.float32

    def __post_init__(self):
        shape = self.shape
        if shape is None:
            shape = np.broadcast_shapes(np.shape(self.low), np.shape(self.high))
        shape = tuple(shape)
        low = np.array(np.broadcast_to(self.low, shape), dtype=self.dtype, copy=True)
        high = np.array(np.broadcast_to(self.high, shape), dtype=self.dtype, copy=True)
        if np.any(np.isnan(low) | np.isnan(high) | (low > high)):
            raise ValueError("Box bounds must satisfy low <= high and cannot be NaN")
        low.flags.writeable = high.flags.writeable = False
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)
        object.__setattr__(self, "shape", shape)

    def sample(self, key):
        low, high = jnp.asarray(self.low), jnp.asarray(self.high)
        if jnp.issubdtype(self.dtype, jnp.integer):
            return jax.random.randint(key, self.shape, low, high + 1, dtype=self.dtype)
        uk, nk, ek = jax.random.split(key, 3)
        bounded_low, bounded_high = jnp.isfinite(low), jnp.isfinite(high)
        safe_low, safe_high = (
            jnp.where(bounded_low, low, 0),
            jnp.where(bounded_high, high, 1),
        )
        uniform = safe_low + jax.random.uniform(uk, self.shape, dtype=self.dtype) * (
            safe_high - safe_low
        )
        normal = jax.random.normal(nk, self.shape, dtype=self.dtype)
        exponential = jax.random.exponential(ek, self.shape, dtype=self.dtype)
        return jnp.where(
            bounded_low & bounded_high,
            uniform,
            jnp.where(
                bounded_low,
                safe_low + exponential,
                jnp.where(bounded_high, safe_high - exponential, normal),
            ),
        )

    def contains(self, value):
        value = jnp.asarray(value)
        if value.shape != self.shape:
            return jnp.bool_(False)
        if np.issubdtype(self.dtype, np.integer) and not jnp.issubdtype(
            value.dtype, jnp.integer
        ):
            return jnp.bool_(False)
        return jnp.all(
            (value >= jnp.asarray(self.low)) & (value <= jnp.asarray(self.high))
        )


@dataclass(frozen=True)
class TupleSpace(Space):
    spaces: tuple[Space, ...]
    shape = None
    dtype = None

    def __len__(self):
        return len(self.spaces)

    def __getitem__(self, index):
        return self.spaces[index]

    def sample(self, key):
        keys = jax.random.split(key, len(self.spaces))
        return tuple(space.sample(k) for space, k in zip(self.spaces, keys))

    def contains(self, value):
        if not isinstance(value, tuple) or len(value) != len(self.spaces):
            return jnp.bool_(False)
        return jnp.all(jnp.asarray([s.contains(x) for s, x in zip(self.spaces, value)]))


def flatdim(space: Space) -> int:
    """Size of a flat encoding; categorical components are one-hot encoded."""
    if isinstance(space, Discrete):
        return int(space.n)
    if isinstance(space, MultiDiscrete):
        return int(space.nvec.sum())
    if isinstance(space, (Box, MultiBinary)):
        return prod(space.shape)
    if isinstance(space, TupleSpace):
        return sum(flatdim(s) for s in space.spaces)
    raise TypeError(f"Unsupported space: {type(space).__name__}")


def flatten(space: Space, value: Any) -> jax.Array:
    """Encode one observation/action as a float32 feature vector."""
    if isinstance(space, Discrete):
        return jax.nn.one_hot(value, space.n, dtype=jnp.float32)
    if isinstance(space, MultiDiscrete):
        if space.nvec.size == 0:
            return jnp.empty((0,), dtype=jnp.float32)
        values = jnp.asarray(value).reshape(-1)
        return jnp.concatenate(
            [jax.nn.one_hot(values[i], int(n)) for i, n in enumerate(space.nvec.flat)]
        )
    if isinstance(space, (Box, MultiBinary)):
        return jnp.asarray(value, dtype=jnp.float32).reshape(-1)
    if isinstance(space, TupleSpace):
        return jnp.concatenate([flatten(s, x) for s, x in zip(space.spaces, value)])
    raise TypeError(f"Unsupported space: {type(space).__name__}")
