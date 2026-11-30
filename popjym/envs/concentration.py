"""The face-down card matching game Concentration."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from popjym.core.deck import feature, num_values, shuffled_deck
from popjym.core.env import POPJymEnv
from popjym.core.spaces import Discrete, MultiBinary, MultiDiscrete, TupleSpace


class ConcentrationState(NamedTuple):
    card_values: jax.Array
    face_up: jax.Array
    in_play: jax.Array
    in_play_count: jax.Array
    last_in_play: jax.Array
    curr_step: jax.Array


class Concentration(POPJymEnv[ConcentrationState]):
    """Match pairs of initially face-down card features."""

    obs_requires_prev_action = True

    def __init__(self, num_decks: int = 1, deck_type: str = "ranks"):
        if deck_type not in ("colors", "ranks"):
            raise ValueError("Concentration supports colors or ranks")
        self.num_decks = num_decks
        self.num_cards = 52 * num_decks
        self.deck_type = deck_type
        self.facedown_card = num_values(deck_type)
        self.episode_length = math.ceil(
            2 * self.num_cards - self.num_cards / (2 * self.num_cards - 1)
        )
        self.max_episode_length = self.episode_length
        self.success_reward_scale = 1.0 / (self.num_cards // 2)
        self.failure_reward_scale = -1.0 / self.episode_length
        self.action_space = Discrete(self.num_cards)
        self.observation_space = MultiDiscrete(
            tuple([self.facedown_card + 1] * self.num_cards)
        )
        self.state_space = TupleSpace(
            (
                MultiDiscrete((self.facedown_card,) * self.num_cards),
                MultiBinary(self.num_cards),
                Discrete(self.num_cards),
                Discrete(self.num_cards),
            )
        )

    def get_state(self, state):
        last = jnp.where(state.last_in_play < 0, self.facedown_card, state.last_in_play)
        return state.card_values, state.face_up.astype(jnp.int8), last[0], last[1]

    def last_observation(self, state):
        """The board shown to the player before the last turn was settled."""
        positions = jnp.arange(self.num_cards)
        visible = state.face_up | jnp.any(
            positions[:, None] == state.last_in_play, axis=1
        )
        return jnp.where(visible, state.card_values, self.facedown_card).astype(
            jnp.int32
        )

    def elapsed_steps(self, state):
        return state.curr_step

    def is_terminated(self, state):
        return jnp.all(state.face_up)

    def get_obs(self, state: ConcentrationState):
        """The current board, with settled mismatches face down as in POPGym."""
        positions = jnp.arange(self.num_cards)
        visible = state.face_up
        visible |= (state.in_play_count >= 1) & (positions == state.in_play[0])
        visible |= (state.in_play_count >= 2) & (positions == state.in_play[1])
        return jnp.where(visible, state.card_values, self.facedown_card).astype(
            jnp.int32
        )

    def reset(self, key: jax.Array):
        values = feature(shuffled_deck(key, self.num_decks), self.deck_type).astype(
            jnp.int32
        )
        state = ConcentrationState(
            values,
            jnp.zeros((self.num_cards,), dtype=jnp.bool_),
            jnp.zeros((2,), dtype=jnp.int32),
            jnp.int32(0),
            jnp.full((2,), -1, dtype=jnp.int32),
            jnp.int32(0),
        )
        return self.get_obs(state), state

    def step(self, key: jax.Array, state: ConcentrationState, action):
        del key
        action = jnp.asarray(action, dtype=jnp.int32)
        truncated = state.curr_step >= self.episode_length - 1
        in_play = state.in_play.at[state.in_play_count].set(action)
        count = state.in_play_count + 1
        obs = self.get_obs(state._replace(in_play=in_play, in_play_count=count))
        last = jnp.where(jnp.arange(2) < count, in_play, -1)
        trying_already_up = ((count >= 1) & state.face_up[in_play[0]]) | (
            (count >= 2) & state.face_up[in_play[1]]
        )
        pair_complete = count == 2
        cards_match = state.card_values[in_play[0]] == state.card_values[in_play[1]]
        matched = (
            pair_complete
            & ~trying_already_up
            & cards_match
            & (in_play[0] != in_play[1])
        )
        failed_pair = pair_complete & ~trying_already_up & ~matched
        matched_faces = state.face_up.at[in_play].set(True)
        face_up = jnp.where(matched, matched_faces, state.face_up)
        reward = jnp.where(
            trying_already_up,
            self.failure_reward_scale * count,
            jnp.where(
                matched,
                self.success_reward_scale,
                jnp.where(failed_pair, 2 * self.failure_reward_scale, 0.0),
            ),
        ).astype(jnp.float32)
        next_count = jnp.where(trying_already_up | pair_complete, 0, count).astype(
            jnp.int32
        )
        terminated = matched & jnp.all(face_up)
        next_state = ConcentrationState(
            state.card_values,
            face_up,
            in_play,
            next_count,
            last,
            state.curr_step + 1,
        )
        return obs, next_state, reward, terminated, truncated, {}


class ConcentrationEasy(Concentration):
    def __init__(self):
        super().__init__(num_decks=1, deck_type="colors")


class ConcentrationMedium(Concentration):
    def __init__(self):
        super().__init__(num_decks=2, deck_type="colors")


class ConcentrationHard(Concentration):
    def __init__(self):
        super().__init__(num_decks=1, deck_type="ranks")
