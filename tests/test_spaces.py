import jax
import jax.numpy as jnp
import numpy as np
import pytest

from popjym import (
    Box,
    Discrete,
    MultiBinary,
    MultiDiscrete,
    TupleSpace,
    flatdim,
    flatten,
)


@pytest.mark.parametrize(
    "space",
    [
        Discrete(4),
        MultiDiscrete(((2, 3), (4, 5))),
        MultiBinary((2, 3)),
        Box((-1, -np.inf, 0, -np.inf), (1, np.inf, np.inf, 2)),
        Box(0, 3, (8,), dtype=jnp.int32),
        TupleSpace((Discrete(3), Box(-1, 1, (2,)))),
    ],
)
def test_samples_are_valid_under_jit_and_vmap(space):
    samples = jax.jit(jax.vmap(space.sample))(jax.random.split(jax.random.key(0), 64))
    assert bool(jax.jit(jax.vmap(space.contains))(samples).all())
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(samples))


def test_contains_rejects_fractional_categories_and_wrong_shapes():
    for space, good, bad in [
        (Discrete(4), 2, 1.5),
        (MultiDiscrete((2, 3)), jnp.array([1, 2]), jnp.array([0.5, 1.5])),
    ]:
        assert bool(space.contains(good))
        assert not bool(space.contains(bad))
        assert not bool(jax.jit(space.contains)(jnp.zeros((3, 7))))
    assert not bool(Box(0, 1, (2,)).contains(jnp.zeros((2, 1))))


def test_categorical_flattening():
    space = TupleSpace((Discrete(3), MultiDiscrete((2, 3)), Box(-1, 1, (2,))))
    result = jax.jit(lambda obs: flatten(space, obs))(
        (jnp.int32(1), jnp.array([0, 2]), jnp.array([0.1, -0.2]))
    )
    assert flatdim(space) == 10
    np.testing.assert_allclose(result, [0, 1, 0, 1, 0, 0, 0, 1, 0.1, -0.2])
