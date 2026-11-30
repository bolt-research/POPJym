"""Report the suit of the first observed card at every timestep."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from popjym.core.deck import shuffled_deck, suit
from popjym.core.env import POPJymEnv
from popjym.core.spaces import Box, Discrete, TupleSpace


class RepeatFirstState(NamedTuple):
    deck: jax.Array
    first: jax.Array
    dealt_counts: jax.Array
    t: jax.Array


class RepeatFirst(POPJymEnv[RepeatFirstState]):
    """Report the first observed suit at every timestep."""

    def __init__(self, num_decks: int = 1):
        self.num_decks = num_decks
        self.num_cards = 52 * num_decks
        self.max_episode_length = self.num_cards - 1
        self.action_space = self.observation_space = Discrete(4)
        self.state_space = TupleSpace((Discrete(4), Box(0, 1, (4,))))

    def get_state(self, state):
        return state.first, (1 - state.dealt_counts / (self.num_cards / 4)).astype(
            jnp.float32
        )

    def get_obs(self, state):
        return suit(state.deck[self.num_cards - state.t]).astype(jnp.int32)

    def elapsed_steps(self, state):
        return state.t - 1

    def is_terminated(self, state):
        return state.t >= self.num_cards

    def is_truncated(self, state):
        return jnp.bool_(False)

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
    def __init__(self):
        super().__init__(num_decks=1)


class RepeatFirstMedium(RepeatFirst):
    def __init__(self):
        super().__init__(num_decks=8)


class RepeatFirstHard(RepeatFirst):
    def __init__(self):
        super().__init__(num_decks=16)
