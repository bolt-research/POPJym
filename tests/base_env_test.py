"""Shared helpers for per-environment tests."""

import jax


def key_stream(seed=0):
    key = jax.random.key(seed)
    while True:
        key, subkey = jax.random.split(key)
        yield subkey
