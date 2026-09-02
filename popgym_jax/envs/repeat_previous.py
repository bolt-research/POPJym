"""Report the suit observed a configured number of timesteps earlier."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from popgym_jax.core.deck import shuffled_deck, suit
from popgym_jax.core.env import POPGymEnv
from popgym_jax.core.spaces import Discrete


class RepeatPreviousState(NamedTuple):
    deck: jax.Array
    history: jax.Array
    dealt_counts: jax.Array
    t: jax.Array


class RepeatPrevious(POPGymEnv[RepeatPreviousState]):
    """Report the suit observed ``k`` timesteps earlier."""

    def __init__(self, num_decks: int = 1, k: int = 4):
        self.num_decks = num_decks
        self.num_cards = 52 * num_decks
        if self.num_cards <= k:
            raise ValueError("k must be smaller than the number of cards")
        self.k = k
        self.max_episode_length = self.num_cards - 1
        self.action_space = self.observation_space = Discrete(4)

    def reset(self, key: jax.Array):
        deck = shuffled_deck(key, self.num_decks)
        first = suit(deck[-1]).astype(jnp.int32)
        history = jnp.zeros((self.num_cards,), dtype=jnp.int32).at[0].set(first)
        counts = jnp.zeros((4,), dtype=jnp.int32).at[first].add(1)
        state = RepeatPreviousState(deck, history, counts, jnp.int32(1))
        return first, state

    def step(self, key: jax.Array, state: RepeatPreviousState, action):
        del key
        eligible = state.t >= self.k
        target = state.history[jnp.maximum(state.t - self.k, 0)]
        correct = jnp.asarray(action, dtype=jnp.int32) == target
        reward = jnp.where(
            eligible, jnp.where(correct, 1.0, -1.0) / (self.num_cards - self.k), 0.0
        ).astype(jnp.float32)
        card = suit(state.deck[self.num_cards - 1 - state.t]).astype(jnp.int32)
        history = state.history.at[state.t].set(card)
        counts = state.dealt_counts.at[card].add(1)
        terminated = state.t == self.num_cards - 1
        next_state = RepeatPreviousState(state.deck, history, counts, state.t + 1)
        return card, next_state, reward, terminated, jnp.bool_(False), {}


class RepeatPreviousEasy(RepeatPrevious):
    pass


class RepeatPreviousMedium(RepeatPrevious):
    def __init__(self):
        super().__init__(num_decks=2, k=32)


class RepeatPreviousHard(RepeatPrevious):
    def __init__(self):
        super().__init__(num_decks=3, k=64)
