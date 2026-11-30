"""The higher/lower card game implemented with a functional JAX deck."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from popjym.core.deck import rank, shuffled_deck
from popjym.core.env import POPJymEnv
from popjym.core.spaces import Box, Discrete


class HigherLowerState(NamedTuple):
    deck: jax.Array
    rank_counts: jax.Array
    current_rank: jax.Array
    t: jax.Array


class HigherLower(POPJymEnv[HigherLowerState]):
    """Predict whether the next card rank is higher or lower."""

    def __init__(self, num_decks: int = 1):
        self.num_decks = num_decks
        self.num_cards = 52 * num_decks
        self.deck_size = self.num_cards
        self.max_episode_length = self.num_cards - 1
        self.action_space = Discrete(2)
        self.observation_space = Discrete(13)
        self.state_space = Box(0, 1, (13,))

    def get_state(self, state):
        return (state.rank_counts / (4 * self.num_decks)).astype(jnp.float32)

    def get_obs(self, state):
        return state.current_rank

    def elapsed_steps(self, state):
        return state.t - 1

    def is_terminated(self, state):
        return state.t >= self.num_cards

    def is_truncated(self, state):
        return jnp.bool_(False)

    def reset(self, key: jax.Array):
        deck = shuffled_deck(key, self.num_decks)
        current = rank(deck[-1]).astype(jnp.int32)
        # POPGym stores these counts in uint8, including for custom deck sizes.
        counts = jnp.zeros((13,), jnp.uint8).at[current].add(1)
        return current, HigherLowerState(deck, counts, current, jnp.int32(1))

    def step(self, key: jax.Array, state: HigherLowerState, action):
        del key
        next_rank = rank(state.deck[self.num_cards - 1 - state.t]).astype(jnp.int32)
        guess_higher = jnp.asarray(action, dtype=jnp.int32) == 0
        push = next_rank == state.current_rank
        correct = (next_rank > state.current_rank) == guess_higher
        reward = jnp.where(push, 0.0, jnp.where(correct, 1.0, -1.0)) / self.deck_size
        counts = state.rank_counts.at[next_rank].add(1)
        terminated = state.t == self.num_cards - 1
        next_state = HigherLowerState(state.deck, counts, next_rank, state.t + 1)
        return (
            next_rank,
            next_state,
            reward.astype(jnp.float32),
            terminated,
            jnp.bool_(False),
            {},
        )


class HigherLowerEasy(HigherLower):
    def __init__(self):
        super().__init__(num_decks=1)


class HigherLowerMedium(HigherLower):
    def __init__(self):
        super().__init__(num_decks=2)


class HigherLowerHard(HigherLower):
    def __init__(self):
        super().__init__(num_decks=3)
