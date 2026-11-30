"""Report the suit observed a configured number of timesteps earlier."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from popjym.core.deck import shuffled_deck, suit
from popjym.core.env import POPJymEnv
from popjym.core.spaces import Box, Discrete, MultiDiscrete, TupleSpace


class RepeatPreviousState(NamedTuple):
    deck: jax.Array
    history: jax.Array
    dealt_counts: jax.Array
    t: jax.Array


class RepeatPrevious(POPJymEnv[RepeatPreviousState]):
    """Report the suit observed ``k`` timesteps earlier."""

    def __init__(self, num_decks: int = 1, k: int = 4):
        self.num_decks = num_decks
        self.num_cards = 52 * num_decks
        if not 0 <= k < self.num_cards:
            raise ValueError("k must be nonnegative and smaller than the number of cards")
        self.k = k
        self.max_episode_length = self.num_cards - 1
        self.action_space = self.observation_space = Discrete(4)
        self.state_space = TupleSpace(
            (MultiDiscrete(np.full(k, 4, dtype=np.int32)), Box(0, 1, (4,)))
        )

    def get_state(self, state):
        if self.k == 0:
            # Upstream hand[-0:] is the whole dealt hand. Only the initial
            # one-card hand broadcasts into the declared empty history.
            cards = jnp.broadcast_to(state.history[:state.t], (0,))
        else:
            indices = state.t - self.k + jnp.arange(self.k)
            cards = jnp.where(indices >= 0, state.history[jnp.maximum(indices, 0)], 0)
        return cards, (1 - state.dealt_counts / (self.num_cards / 4)).astype(
            jnp.float32
        )

    def get_obs(self, state):
        return state.history[state.t - 1]

    def elapsed_steps(self, state):
        return state.t - 1

    def is_terminated(self, state):
        return state.t >= self.num_cards

    def is_truncated(self, state):
        return jnp.bool_(False)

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
        # Indexing POPGym's dealt hand by -k selects the first card when k is zero.
        target_index = 0 if self.k == 0 else jnp.maximum(state.t - self.k, 0)
        target = state.history[target_index]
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
