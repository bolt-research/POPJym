"""A card-counting task in which the agent is queried on past events."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from popjym.core.deck import feature, num_values, shuffled_deck
from popjym.core.env import POPJymEnv
from popjym.core.spaces import Box, Discrete, MultiDiscrete, TupleSpace


class CountRecallState(NamedTuple):
    value_deck: jax.Array
    query_deck: jax.Array
    counts: jax.Array
    query_counts: jax.Array
    query: jax.Array
    last_obs: jax.Array
    t: jax.Array


class CountRecall(POPJymEnv[CountRecallState]):
    """Answer how often the queried card feature has appeared so far."""

    def __init__(
        self, num_decks: int = 1, error_clamp: float = 0.5, deck_type: str = "colors"
    ):
        self.error_clamp = error_clamp  # POPGym exposes this alongside its binary reward.
        self.num_decks = num_decks
        self.num_cards = 52 * num_decks
        self.deck_type = deck_type
        self.num_distinct_cards = num_values(deck_type)
        self.max_card_count = self.num_cards // self.num_distinct_cards
        self.max_episode_length = self.num_cards - 1
        self.reward_scale = 1.0 / self.max_episode_length
        self.observation_space = MultiDiscrete(
            (self.num_distinct_cards, self.num_distinct_cards)
        )
        self.action_space = Discrete(self.max_card_count + 1)
        self.state_space = TupleSpace(
            (
                Box(0, 1, (self.num_distinct_cards,)),
                Box(0, 1, (self.num_distinct_cards,)),
                self.observation_space,
            )
        )

    def get_state(self, state):
        return (
            (state.counts / self.max_card_count).astype(jnp.float32),
            (state.query_counts / self.max_card_count).astype(jnp.float32),
            state.last_obs,
        )

    def get_obs(self, state):
        return state.last_obs

    def elapsed_steps(self, state):
        return state.t - 1

    def is_terminated(self, state):
        return state.t >= self.num_cards

    def is_truncated(self, state):
        return jnp.bool_(False)

    def reset(self, key: jax.Array):
        value_key, query_key = jax.random.split(key)
        value_deck = shuffled_deck(value_key, self.num_decks)
        query_deck = shuffled_deck(query_key, self.num_decks)
        value = feature(value_deck[-1], self.deck_type).astype(jnp.int32)
        query = feature(query_deck[-1], self.deck_type).astype(jnp.int32)
        counts = jnp.zeros((self.num_distinct_cards,), jnp.int32).at[value].add(1)
        query_counts = jnp.zeros((self.num_distinct_cards,), jnp.int32).at[query].add(1)
        obs = jnp.array([value, query], dtype=jnp.int32)
        state = CountRecallState(
            value_deck, query_deck, counts, query_counts, query, obs, jnp.int32(1)
        )
        return obs, state

    def step(self, key: jax.Array, state: CountRecallState, action):
        del key
        expected = state.counts[state.query]
        correct = jnp.asarray(action, dtype=jnp.int32) == expected
        reward = (jnp.where(correct, 1.0, -1.0) * self.reward_scale).astype(jnp.float32)
        idx = self.num_cards - 1 - state.t
        value = feature(state.value_deck[idx], self.deck_type).astype(jnp.int32)
        query = feature(state.query_deck[idx], self.deck_type).astype(jnp.int32)
        counts = state.counts.at[value].add(1)
        query_counts = state.query_counts.at[query].add(1)
        obs = jnp.array([value, query], dtype=jnp.int32)
        terminated = state.t == self.num_cards - 1
        next_state = CountRecallState(
            state.value_deck,
            state.query_deck,
            counts,
            query_counts,
            query,
            obs,
            state.t + 1,
        )
        return obs, next_state, reward, terminated, jnp.bool_(False), {"counts": counts}


class CountRecallEasy(CountRecall):
    pass


class CountRecallMedium(CountRecall):
    def __init__(self, *args, **kwargs):
        super().__init__(num_decks=2, deck_type="suits")


class CountRecallHard(CountRecall):
    def __init__(self, *args, **kwargs):
        super().__init__(num_decks=4, deck_type="ranks")
