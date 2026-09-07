"""Vectorized environment sampling for recurrent PPO."""

import equinox as eqx
import jax
import jax.numpy as jnp

from popjym.baselines.agents.preprocessing import encode_inputs
from popjym.baselines.ppo.config import PPOConfig
from popjym.baselines.ppo.state import RunnerState, Transition
from popjym.core.spaces import flatten


def collect_rollout(model, runner, env, config: PPOConfig):
    """Collect time-major sequences and bootstrap values before auto-reset."""
    cfg = config

    def step(runner, _):
        key, action_key, step_key, reset_key = jax.random.split(runner.key, 4)
        inputs = encode_inputs(
            env,
            runner.observation,
            runner.previous_action,
            runner.previous_reward,
            runner.starts,
        )
        memory, policy, values = eqx.filter_vmap(model)(
            runner.memory, inputs[:, None], runner.starts[:, None]
        )
        action, stored_action, log_probs = jax.vmap(model.sample)(
            policy[:, 0], jax.random.split(action_key, cfg.num_envs)
        )
        observation, env_state, reward, term, trunc, _ = jax.vmap(env.step)(
            jax.random.split(step_key, cfg.num_envs), runner.env_state, action
        )
        done = term | trunc
        encoded_action = jax.vmap(lambda a: flatten(env.action_space, a))(action)
        # Value the actual successor BEFORE auto-reset, without committing this
        # preview carry (the successor will be consumed on the next step).
        next_inputs = encode_inputs(
            env, observation, encoded_action, reward, jnp.zeros_like(done)
        )
        _, _, next_values = eqx.filter_vmap(model)(
            memory, next_inputs[:, None], jnp.zeros((cfg.num_envs, 1), bool)
        )
        reset_obs, reset_state = jax.vmap(env.reset)(
            jax.random.split(reset_key, cfg.num_envs)
        )

        def select_reset(reset, current):
            mask = done.reshape((cfg.num_envs,) + (1,) * (current.ndim - 1))
            return jnp.where(mask, reset, current)

        obs = jax.tree.map(select_reset, reset_obs, observation)
        env_state = jax.tree.map(select_reset, reset_state, env_state)
        returns = runner.episode_return + reward
        lengths = runner.episode_length + 1
        transition = Transition(
            inputs,
            runner.starts,
            stored_action,
            log_probs,
            values[:, 0],
            reward,
            term,
            trunc,
            next_values[:, 0],
            jnp.where(done, returns, 0),
            jnp.where(done, lengths, 0),
        )
        runner = RunnerState(
            key,
            env_state,
            obs,
            memory,
            encoded_action,
            reward,
            done,
            jnp.where(done, 0.0, returns),
            jnp.where(done, 0, lengths),
        )
        return runner, transition

    return jax.lax.scan(step, runner, None, length=cfg.num_steps)
