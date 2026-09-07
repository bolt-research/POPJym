"""PPO initialization, clipped objectives, and sequence-minibatched optimization."""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

import popjym
from popjym.baselines.agents.recurrent import RecurrentActorCritic
from popjym.baselines.ppo.advantages import compute_gae
from popjym.baselines.ppo.config import PPOConfig
from popjym.baselines.ppo.rollout import collect_rollout
from popjym.baselines.ppo.state import RunnerState, TrainState
from popjym.core.spaces import flatdim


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
        return collect_rollout(model, runner, self.env, self.config)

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
