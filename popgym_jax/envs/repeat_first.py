"""Report the suit of the first observed card at every timestep."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from popgym_jax.core.deck import shuffled_deck, suit
from popgym_jax.core.env import POPGymEnv
from popgym_jax.core.spaces import Discrete


class RepeatFirstState(NamedTuple):
    deck: jax.Array
    first: jax.Array
    dealt_counts: jax.Array
    t: jax.Array


class RepeatFirst(POPGymEnv[RepeatFirstState]):
    """Report the first observed suit at every timestep."""

    def __init__(self, num_decks: int = 1):
        self.num_decks = num_decks
        self.num_cards = 52 * num_decks
        self.max_episode_length = self.num_cards - 1
        self.action_space = self.observation_space = Discrete(4)

    def reset(self, key: jax.Array):
        deck = shuffled_deck(key, self.num_decks)
        first = suit(deck[-1]).astype(jnp.int32)
        counts = jnp.zeros((4,), dtype=jnp.int32).at[first].add(1)
        return first, RepeatFirstState(deck, first, counts, jnp.int32(1))

    def step(self, key: jax.Array, state: RepeatFirstState, action):
        del key
        correct = jnp.asarray(action, dtype=jnp.int32) == state.first
        reward = (jnp.where(correct, 1.0, -1.0) / (self.num_cards - 1)).astype(
            jnp.float32
        )
        card = suit(state.deck[self.num_cards - 1 - state.t]).astype(jnp.int32)
        counts = state.dealt_counts.at[card].add(1)
        terminated = state.t == self.num_cards - 1
        next_state = RepeatFirstState(state.deck, state.first, counts, state.t + 1)
        return card, next_state, reward, terminated, jnp.bool_(False), {}


class RepeatFirstEasy(RepeatFirst):
    pass


class RepeatFirstMedium(RepeatFirst):
    def __init__(self):
        super().__init__(num_decks=8)


class RepeatFirstHard(RepeatFirst):
    def __init__(self):
        super().__init__(num_decks=16)
