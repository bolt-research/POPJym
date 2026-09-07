"""Sequence-minibatched recurrent PPO in JAX/Equinox, with Optax updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

import popjym
from popjym.baselines.agent import RecurrentActorCritic, encode_inputs
from popjym.core.spaces import flatdim, flatten


@dataclass(frozen=True)
class PPOConfig:
    env_id: str = "RepeatFirstEasy"
    memory: str = "GRU"
    seed: int = 0
    total_timesteps: int = 1_048_576
    num_envs: int = 32
    num_steps: int = 128
    num_minibatches: int = 4
    update_epochs: int = 4
    hidden_size: int = 64
    num_layers: int = 1
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5

    def __post_init__(self):
        for name in (
            "num_envs",
            "num_steps",
            "num_minibatches",
            "update_epochs",
            "total_timesteps",
            "num_layers",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.num_envs % self.num_minibatches:
            raise ValueError(
                "num_envs must be divisible by num_minibatches (whole sequences are minibatched)"
            )
        if self.total_timesteps % (self.num_envs * self.num_steps):
            raise ValueError(
                "total_timesteps must be divisible by num_envs * num_steps"
            )
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be in [0, 1]")
        if self.learning_rate <= 0 or self.clip_eps <= 0 or self.max_grad_norm <= 0:
            raise ValueError(
                "learning_rate, clip_eps and max_grad_norm must be positive"
            )

    @property
    def num_updates(self):
        return self.total_timesteps // (self.num_envs * self.num_steps)


class RunnerState(NamedTuple):
    key: jax.Array
    env_state: Any
    observation: Any
    memory: Any
    previous_action: jax.Array
    previous_reward: jax.Array
    starts: jax.Array
    episode_return: jax.Array
    episode_length: jax.Array


class Transition(NamedTuple):
    inputs: jax.Array
    starts: jax.Array
    actions: jax.Array
    log_probs: jax.Array
    values: jax.Array
    rewards: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    next_values: jax.Array
    episode_returns: jax.Array
    episode_lengths: jax.Array


class TrainState(eqx.Module):
    model: RecurrentActorCritic
    optimizer_state: Any
    runner: RunnerState
    updates: jax.Array


def compute_gae(
    rewards, values, next_values, terminated, truncated, gamma=0.99, gae_lambda=0.95
):
    """Bootstrap at truncation using the final observation; never cross resets."""

    def backward(advantage, transition):
        reward, value, next_value, term, trunc = transition
        delta = reward + gamma * (~term) * next_value - value
        advantage = delta + gamma * gae_lambda * (~(term | trunc)) * advantage
        return advantage, advantage

    _, advantages = jax.lax.scan(
        backward,
        jnp.zeros_like(values[0]),
        (rewards, values, next_values, terminated, truncated),
        reverse=True,
    )
    return advantages, advantages + values


class PPO:
    """Build once, then call ``initialize(key)`` and JIT-compiled ``update``.

    Rollouts preserve one full time sequence per environment. Minibatches
    shuffle environments only; each carries its stored initial recurrent state.
    The BPTT horizon is ``num_steps`` and episode boundaries use memax starts.
    """

    def __init__(self, config: PPOConfig, env=None, *, memory_kwargs=None):
        self.config = config
        self.env = popjym.make(config.env_id) if env is None else env
        self.memory_kwargs = memory_kwargs
        steps = config.num_updates * config.update_epochs * config.num_minibatches
        lr = (
            optax.linear_schedule(config.learning_rate, 0.0, steps)
            if config.anneal_lr
            else config.learning_rate
        )
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm), optax.adam(lr, eps=1e-5)
        )

    def initialize(self, key):
        key, model_key, reset_key = jax.random.split(key, 3)
        cfg, env = self.config, self.env
        model = RecurrentActorCritic(
            env.observation_space,
            env.action_space,
            key=model_key,
            memory=cfg.memory,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            memory_kwargs=self.memory_kwargs,
        )
        observation, env_state = jax.vmap(env.reset)(
            jax.random.split(reset_key, cfg.num_envs)
        )
        memory = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (cfg.num_envs,) + x.shape),
            model.initialize_carry(),
        )
        runner = RunnerState(
            key,
            env_state,
            observation,
            memory,
            jnp.zeros((cfg.num_envs, flatdim(env.action_space))),
            jnp.zeros(cfg.num_envs),
            jnp.ones(cfg.num_envs, bool),
            jnp.zeros(cfg.num_envs),
            jnp.zeros(cfg.num_envs, jnp.int32),
        )
        return TrainState(
            model,
            self.optimizer.init(eqx.filter(model, eqx.is_inexact_array)),
            runner,
            jnp.int32(0),
        )

    def _rollout(self, model, runner):
        env, cfg = self.env, self.config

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

    @eqx.filter_jit
    def update(self, state):
        cfg = self.config
        initial_memory = state.runner.memory
        runner, trajectory = self._rollout(state.model, state.runner)
        advantages, targets = compute_gae(
            trajectory.rewards,
            trajectory.values,
            trajectory.next_values,
            trajectory.terminated,
            trajectory.truncated,
            cfg.gamma,
            cfg.gae_lambda,
        )
        trajectory, advantages, targets, initial_memory = jax.tree.map(
            jax.lax.stop_gradient, (trajectory, advantages, targets, initial_memory)
        )
        parameters, static = eqx.partition(state.model, eqx.is_inexact_array)

        def loss(model, batch, memory, advantage, target, entropy_key):
            _, policy, values = eqx.filter_vmap(model)(
                memory, batch.inputs, batch.starts
            )
            log_probs = model.log_prob(policy, batch.actions)
            log_ratio = log_probs - batch.log_probs
            ratio = jnp.exp(log_ratio)
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            policy_loss = -jnp.minimum(
                ratio * advantage,
                jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * advantage,
            ).mean()
            clipped_value = batch.values + jnp.clip(
                values - batch.values, -cfg.clip_eps, cfg.clip_eps
            )
            value_loss = (
                0.5
                * jnp.maximum(
                    (values - target) ** 2, (clipped_value - target) ** 2
                ).mean()
            )
            entropy = model.entropy(policy, entropy_key).mean()
            total = (
                policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
            )
            return total, {
                "loss": total,
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy,
                "approx_kl": ((ratio - 1) - log_ratio).mean(),
                "clip_fraction": (jnp.abs(ratio - 1) > cfg.clip_eps).mean(),
            }

        def epoch(carry, _):
            params, optimizer_state, key = carry
            key, permutation_key = jax.random.split(key)
            indices = jax.random.permutation(permutation_key, cfg.num_envs).reshape(
                cfg.num_minibatches, -1
            )

            def minibatch(carry, indices):
                params, optimizer_state, key = carry
                key, entropy_key = jax.random.split(key)
                # [time, env, ...] -> [minibatch_env, time, ...], preserving order.
                take = lambda x: jnp.swapaxes(jnp.take(x, indices, axis=1), 0, 1)
                batch, advantage, target = jax.tree.map(
                    take, (trajectory, advantages, targets)
                )
                memory = jax.tree.map(lambda x: x[indices], initial_memory)
                model = eqx.combine(params, static)
                (_, metrics), grads = eqx.filter_value_and_grad(loss, has_aux=True)(
                    model, batch, memory, advantage, target, entropy_key
                )
                # JAX's complex gradient convention requires conjugation for
                # descent on real losses (some memax models use complex weights).
                grads = jax.tree.map(jnp.conj, grads)
                metrics["grad_norm"] = optax.global_norm(grads)
                updates, optimizer_state = self.optimizer.update(
                    grads, optimizer_state, params
                )
                params = eqx.apply_updates(params, updates)
                return (params, optimizer_state, key), metrics

            return jax.lax.scan(minibatch, (params, optimizer_state, key), indices)

        (parameters, optimizer_state, key), metrics = jax.lax.scan(
            epoch,
            (parameters, state.optimizer_state, runner.key),
            None,
            length=cfg.update_epochs,
        )
        model = eqx.combine(parameters, static)
        completed = trajectory.terminated | trajectory.truncated
        count = completed.sum()
        metrics = jax.tree.map(jnp.mean, metrics)
        metrics.update(
            {
                "completed_episodes": count,
                "episode_return_sum": trajectory.episode_returns.sum(),
                "episode_return_mean": trajectory.episode_returns.sum()
                / jnp.maximum(count, 1),
                "episode_length_mean": trajectory.episode_lengths.sum()
                / jnp.maximum(count, 1),
                "reward_mean": trajectory.rewards.mean(),
                "timesteps": (state.updates + 1) * cfg.num_envs * cfg.num_steps,
            }
        )
        return TrainState(
            model, optimizer_state, runner._replace(key=key), state.updates + 1
        ), metrics


def evaluate(model, env, key, num_episodes=8, *, deterministic=True):
    """Evaluate complete episodes with fresh carries and no training updates."""
    if num_episodes < 1:
        raise ValueError("num_episodes must be positive")

    @eqx.filter_jit
    def run(model, keys):
        def episode(key):
            key, reset_key = jax.random.split(key)
            obs, state = env.reset(reset_key)
            carry = (
                key,
                state,
                obs,
                model.initialize_carry(),
                jnp.zeros(flatdim(env.action_space)),
                jnp.float32(0),
                jnp.bool_(True),
                jnp.float32(0),
                jnp.int32(0),
                jnp.bool_(False),
            )

            def step(carry):
                (
                    key,
                    state,
                    obs,
                    memory,
                    prev_action,
                    prev_reward,
                    start,
                    total,
                    length,
                    _,
                ) = carry
                key, action_key, step_key = jax.random.split(key, 3)
                batched_obs = jax.tree.map(lambda x: x[None], obs)
                inputs = encode_inputs(
                    env, batched_obs, prev_action[None], prev_reward[None], start[None]
                )
                memory, policy, _ = model(memory, inputs, start[None])
                action, _, _ = model.sample(
                    policy[0], action_key, deterministic=deterministic
                )
                obs, state, reward, term, trunc, _ = env.step(step_key, state, action)
                return (
                    key,
                    state,
                    obs,
                    memory,
                    flatten(env.action_space, action),
                    reward,
                    jnp.bool_(False),
                    total + reward,
                    length + 1,
                    term | trunc,
                )

            result = jax.lax.while_loop(
                lambda c: ~c[-1] & (c[-2] < env.max_episode_length), step, carry
            )
            return result[-3], result[-2]

        return jax.vmap(episode)(keys)

    returns, lengths = run(model, jax.random.split(key, num_episodes))
    return {"returns": returns, "lengths": lengths, "mean_return": returns.mean()}
