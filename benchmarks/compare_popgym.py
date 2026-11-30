"""Compare native environment interaction and open-loop rollout throughput.

Run with the reference extra installed. Inputs are shared random actions generated
before timing. Initial resets, JIT compilation, and warm-up are excluded from the
samples. Each timed run starts from a fresh seeded state and includes episode resets.
Single-env calls synchronize after each step. Batched JAX calls materialize a
trajectory of observations, rewards, done flags, and info on device. The POPGym
reference advances independent instances sequentially and discards step outputs.
The JIT column times tracing and compilation of the step or rollout, excluding
initialization. The same compilation time is attached to each timed repeat.

From the repository root:
    JAX_PLATFORMS=cpu uv run --locked --extra reference python benchmarks/compare_popgym.py --csv results.csv
"""

import argparse
import csv
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import popgym

import popjym
from popjym.core.spaces import Box, Discrete, MultiDiscrete


def random_actions(space, shape, seed):
    rng = np.random.default_rng(seed)
    if isinstance(space, Discrete):
        return rng.integers(space.n, size=shape, dtype=np.int32)
    if isinstance(space, MultiDiscrete):
        return rng.integers(space.nvec, size=shape + space.shape, dtype=np.int32)
    if isinstance(space, Box):
        values = rng.uniform(space.low, space.high, size=shape + space.shape)
        return values.astype(space.dtype)
    raise TypeError(space)


def single_step(env):
    @jax.jit
    def tick(key, state, action):
        key, step_key, reset_key = jax.random.split(key, 3)
        obs, state, reward, term, trunc, info = env.step(step_key, state, action)
        done = term | trunc
        state = jax.lax.cond(done, lambda: env.reset(reset_key)[1], lambda: state)
        return key, state, (obs, reward, done, info)

    return tick


def batch_rollout(env):
    def tick(carry, actions):
        key, state = carry
        key, step_key, reset_key = jax.random.split(key, 3)
        size = actions.shape[0]
        step_keys = jax.random.split(step_key, size)
        obs, state, reward, term, trunc, info = jax.vmap(env.step)(
            step_keys, state, actions
        )
        done = term | trunc

        def reset_ended():
            def maybe_reset(inputs):
                ended, key_i, state_i = inputs
                return jax.lax.cond(ended, lambda: env.reset(key_i)[1], lambda: state_i)

            # Mapping scalar predicates avoids generating a new board/maze for live slots.
            return jax.lax.map(maybe_reset, (done, jax.random.split(reset_key, size), state))

        state = jax.lax.cond(jnp.any(done), reset_ended, lambda: state)
        return (key, state), (obs, reward, done, info)

    @jax.jit
    def rollout(key, state, actions):
        return jax.lax.scan(tick, (key, state), actions)

    return rollout


def time_reference(refs, actions, seed, batched):
    for i, env in enumerate(refs):
        env.reset(seed=seed + i)
    episodes = 0
    start = perf_counter()
    if batched:
        for row in actions:
            for env, action in zip(refs, row):
                _, _, term, trunc, _ = env.step(action)
                if term or trunc:
                    env.reset()
                    episodes += 1
    else:
        env = refs[0]
        for action in actions:
            _, _, term, trunc, _ = env.step(action)
            if term or trunc:
                env.reset()
                episodes += 1
    return perf_counter() - start, episodes


def time_jax(kernel, inputs, actions, batched):
    key, state = inputs
    episodes = 0
    start = perf_counter()
    if batched:
        _, (_, _, done, _) = jax.block_until_ready(kernel(key, state, actions))
        elapsed = perf_counter() - start
        return elapsed, int(np.asarray(done).sum())

    for action in actions:
        key, state, (_, _, done, _) = kernel(key, state, action)
        episodes += bool(done)  # Complete each call before issuing the next one.
    return perf_counter() - start, episodes


def measure(env_id, size, steps, repeats, seed):
    batched = size > 1
    mode = "rollout" if batched else "interactive"
    env = popjym.make(env_id)
    refs = [getattr(popgym.envs, env_id)() for _ in range(size)]
    kernel = batch_rollout(env) if batched else single_step(env)
    reset = jax.jit(jax.vmap(env.reset) if batched else env.reset)

    def initial_inputs(run_seed):
        key, reset_key = jax.random.split(jax.random.key(run_seed))
        reset_keys = jax.random.split(reset_key, size) if batched else reset_key
        _, state = reset(reset_keys)
        return jax.block_until_ready((key, state))

    rows = []
    for repeat in range(repeats + 1):
        run_seed = seed + repeat * 1009
        shape = (steps, size) if batched else (steps,)
        actions = random_actions(env.action_space, shape, run_seed)
        # Interactive callers supply host actions. Open-loop rollouts take a device array.
        jax_actions = jax.block_until_ready(jax.device_put(actions)) if batched else actions
        inputs = initial_inputs(run_seed)
        if repeat == 0:
            example = jax_actions if batched else jax_actions[0]
            start = perf_counter()
            kernel.lower(*inputs, example).compile()
            compile_s = perf_counter() - start

        # Alternate the two implementations' measurement order. Run 0 warms up both.
        order = ("POPJym", "POPGym") if repeat % 2 else ("POPGym", "POPJym")
        for name in order:
            if name == "POPJym":
                elapsed, episodes = time_jax(kernel, inputs, jax_actions, batched)
            else:
                elapsed, episodes = time_reference(refs, actions, run_seed, batched)
            if repeat:
                rows.append({
                    "env": env_id,
                    "mode": mode,
                    "implementation": name,
                    "repeat": repeat,
                    "seed": run_seed,
                    "batch": size,
                    "steps_per_env": steps,
                    "elapsed_s": elapsed,
                    "transitions_per_s": size * steps / elapsed,
                    "episodes": episodes,
                    "jit_compile_s": compile_s if name == "POPJym" else "",
                })
    for env_ref in refs:
        env_ref.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--envs", nargs="+", choices=popjym.registered_envs, default=popjym.registered_envs
    )
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.batch < 2 or min(args.steps, args.repeats) < 1:
        parser.error("batch must be >=2 and steps/repeats must be >=1")
    print(f"Python {sys.version.split()[0]}, JAX {jax.__version__}, {jax.devices()}, "
          f"POPGym {version('popgym')}, NumPy {np.__version__}", flush=True)
    with args.csv.open("w", newline="") as output:
        writer = None
        for env_id in args.envs:
            for size in (1, args.batch):
                rows = measure(env_id, size, args.steps, args.repeats, args.seed)
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)
                output.flush()
                reference, native = (
                    median(r["transitions_per_s"] for r in rows if r["implementation"] == name)
                    for name in ("POPGym", "POPJym")
                )
                print(
                    f"{env_id:29} B={size:3d}  POPGym {reference:10,.0f}  "
                    f"POPJym {native:10,.0f}  {native / reference:6.2f}x",
                    flush=True,
                )


if __name__ == "__main__":
    main()
