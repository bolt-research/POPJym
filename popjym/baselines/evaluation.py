"""Complete-episode evaluation shared by baseline agents."""

import equinox as eqx
import jax
import jax.numpy as jnp

from popjym.baselines.agents.preprocessing import encode_inputs
from popjym.core.spaces import flatdim, flatten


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
