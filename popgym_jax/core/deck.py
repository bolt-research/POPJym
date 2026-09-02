"""Functional JAX helpers for POPGym's standard 52-card decks.

This module mirrors :mod:`popgym.core.deck`, but represents a shuffled deck as
a JAX integer array so it can live inside an environment PyTree.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

DECK_SIZE = 52
NUM_SUITS = 4
NUM_RANKS = 13
NUM_COLORS = 2
RANKS = ("a", "2", "3", "4", "5", "6", "7", "8", "9", "10", "j", "q", "k")
SUITS = ("s", "d", "c", "h")
COLORS = ("b", "r")


def shuffled_deck(key: jax.Array, num_decks: int) -> jax.Array:
    """Return a shuffled array of unique card indices."""

    return jax.random.permutation(
        key, jnp.arange(DECK_SIZE * num_decks, dtype=jnp.int32)
    )


def suit(card: jax.Array) -> jax.Array:
    return jnp.mod(card, DECK_SIZE) % NUM_SUITS


def rank(card: jax.Array) -> jax.Array:
    return jnp.mod(card, DECK_SIZE) // NUM_SUITS


def color(card: jax.Array) -> jax.Array:
    return jnp.mod(card, DECK_SIZE) % NUM_COLORS


def feature(card: jax.Array, kind: str) -> jax.Array:
    if kind == "colors":
        return color(card)
    if kind == "suits":
        return suit(card)
    if kind == "ranks":
        return rank(card)
    raise ValueError(f"Unknown card feature: {kind}")


def num_values(kind: str) -> int:
    return {"colors": NUM_COLORS, "suits": NUM_SUITS, "ranks": NUM_RANKS}[kind]
