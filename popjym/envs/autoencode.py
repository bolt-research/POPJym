"""A game similar to Simon in which cards are recalled in reverse order."""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp

from popjym.core.deck import shuffled_deck, suit
from popjym.core.env import POPJymEnv
from popjym.core.spaces import Box, Discrete, MultiDiscrete, TupleSpace


class Mode(IntEnum):
    PLAY = 0
    WATCH = 1


class AutoencodeState(NamedTuple):
    deck: jax.Array
    draw_count: jax.Array
    recall_index: jax.Array
    mode: jax.Array


class Autoencode(POPJymEnv[AutoencodeState]):
    """Observe card suits, then reproduce the sequence in reverse."""

    WATCH = int(Mode.WATCH)
    PLAY = int(Mode.PLAY)

    def __init__(self, num_decks: int = 1):
        self.num_decks = num_decks
        self.num_cards = 52 * num_decks
        self.max_episode_length = self.num_cards * 2 - 1
        self.action_space = Discrete(4)
        self.observation_space = TupleSpace((Discrete(2), Discrete(4)))
        self.state_space = TupleSpace(
            (MultiDiscrete((4,) * self.num_cards), Discrete(2), Box(0, 1, (1,)))
        )

    def get_state(self, state):
        hand_size = jnp.where(
            state.mode == self.WATCH, state.draw_count, state.recall_index + 1
        )
        return (
            suit(state.deck),
            state.mode,
            jnp.asarray([hand_size / self.num_cards], dtype=jnp.float32),
        )

    def get_obs(self, state):
        card = suit(state.deck[self.num_cards - state.draw_count])
        card = jnp.where(state.recall_index < self.num_cards - 1, 0, card)
        return state.mode, card.astype(jnp.int32)

    def elapsed_steps(self, state):
        return state.draw_count - 1 + self.num_cards - 1 - state.recall_index

    def is_terminated(self, state):
        return state.recall_index < 0

    def is_truncated(self, state):
        return jnp.bool_(False)

    def reset(self, key: jax.Array):
        deck = shuffled_deck(key, self.num_decks)
        state = AutoencodeState(
            deck=deck,
            draw_count=jnp.int32(1),
            recall_index=jnp.int32(self.num_cards - 1),
            mode=jnp.int32(self.WATCH),
        )
        return (state.mode, suit(deck[-1])), state

    def step(self, key: jax.Array, state: AutoencodeState, action):
        del key

        def watch(_):
            card = state.deck[self.num_cards - 1 - state.draw_count]
            draw_count = state.draw_count + 1
            mode = jnp.where(
                draw_count == self.num_cards, self.PLAY, self.WATCH
            ).astype(jnp.int32)
            next_state = state._replace(draw_count=draw_count, mode=mode)
            return (mode, suit(card)), next_state, jnp.float32(0), jnp.bool_(False)

        def play(_):
            card = state.deck[self.num_cards - 1 - state.recall_index]
            correct = jnp.asarray(action, dtype=jnp.int32) == suit(card)
            reward = jnp.where(correct, 1.0, -1.0) / self.num_cards
            terminated = state.recall_index == 0
            next_state = state._replace(recall_index=state.recall_index - 1)
            obs = (jnp.int32(self.PLAY), jnp.int32(0))
            return obs, next_state, reward.astype(jnp.float32), terminated

        obs, next_state, reward, terminated = jax.lax.cond(
            state.mode == self.WATCH, watch, play, operand=None
        )
        return obs, next_state, reward, terminated, jnp.bool_(False), {}


class AutoencodeEasy(Autoencode):
    pass


class AutoencodeMedium(Autoencode):
    def __init__(self):
        super().__init__(num_decks=2)


class AutoencodeHard(Autoencode):
    def __init__(self):
        super().__init__(num_decks=3)
