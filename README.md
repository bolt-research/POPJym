# POPJym

[![Tests](https://github.com/bolt-research/POPJym/actions/workflows/tests.yml/badge.svg)](https://github.com/bolt-research/POPJym/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-%3E%3D3.10-3776AB.svg)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/JAX-JIT%20%7C%20vmap-orange.svg)](https://docs.jax.dev/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure JAX implementations of the partially observable reinforcement-learning
environments from [POPGym](https://github.com/proroklab/popgym).

This project preserves the tasks, difficulty settings, rewards, and episode
semantics of POPGym while replacing mutable Gymnasium environments with a
functional interface designed for `jax.jit`, `jax.vmap`, and `jax.lax.scan`.
The port currently tracks upstream commit
[`410d5aa`](https://github.com/proroklab/popgym/commit/410d5aa626dae8024f498354d8781a0d1870c399).

The optional PPO baseline uses Equinox and
[memax](https://github.com/smorad/memax) recurrent models.

## Highlights

- **16 environment families** with Easy, Medium, and Hard variants: 48
  registered environments in total.
- **JAX-native state:** every episode state is an explicit PyTree.
- **Pure functional API:** randomness is controlled with explicit PRNG keys.
- **Compilation and batching:** `reset` and `step` work with `jax.jit` and
  `jax.vmap`.
- **Gymnax-compatible adapter:** legacy five-value or Gymnax 1.x six-value steps, parameter arguments,
  and automatic reset without adding Gymnax as a dependency.
- **Minimal runtime:** JAX is the only direct dependency; Gymnasium, Gymnax,
  and `mazelib` are not required.
- **Familiar organization:** environment modules and registration groups follow
  the structure of the original POPGym repository.
- **Recurrent PPO:** sequence minibatches, 25 memax memory models, categorical
  and bounded continuous policies, checkpoints, and evaluation.

## Installation

Python 3.10 or newer is required.

### From source with `uv`

```bash
git clone https://github.com/bolt-research/POPJym.git
cd POPJym
uv sync
```

### Editable install with `pip`

```bash
git clone https://github.com/bolt-research/POPJym.git
cd POPJym
pip install -e .
```

The package can also be installed directly from GitHub:

```bash
pip install "popjym @ git+https://github.com/bolt-research/POPJym.git"
```

For GPU or TPU support, install the appropriate JAX build by following the
[official JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

## Quick start

Create a registered difficulty variant and run one transition:

```python
import jax
import popjym

env = popjym.make("RepeatPreviousEasy")

reset_key, action_key, step_key = jax.random.split(jax.random.key(0), 3)
observation, state = env.reset(reset_key)
action = env.sample_action(action_key)

observation, state, reward, terminated, truncated, info = env.step(
    step_key, state, action
)
done = terminated | truncated
```

Every environment implements the same functional interface:

```text
reset(key) -> observation, state

step(key, state, action)
    -> observation, next_state, reward, terminated, truncated, info
```

The caller owns the returned `state` and supplies a fresh PRNG key whenever
randomness is required. The native API does not reset automatically at the end
of an episode, and `terminated` remains distinct from `truncated`.

Spaces are attributes on native environments:

```python
env.observation_space
env.action_space
env.state_space
assert env.state_space.contains(env.get_state(state))
assert env.observation_space.contains(env.get_obs(state))
features = popjym.flatten(env.observation_space, observation)
```

`get_state(state)` returns the privileged state defined by POPGym. The full
simulator PyTree returned by `reset/step` also stores implementation data such
as deck order and counters. `get_obs(state)` retrieves the last observation,
including its sampled sensor noise. Both methods support JIT and vmap.

Other common utilities are `name`, `unwrapped`, `num_actions`,
`observation_size`, `elapsed_steps(state)`, `is_terminated(state)`,
`is_truncated(state)`, `is_terminal(state)`, and `discount(state)`.
`num_actions` is the categorical cardinality (the product for MultiDiscrete),
or the number of continuous action coordinates for Box. `observation_size`
is the flat feature count, including one-hot categorical encodings.
`discount` is zero only at natural termination; time limits retain bootstrap.
`observability_level` and `obs_requires_prev_action` match POPGym metadata.

## Gymnax-compatible API

Use `make_gymnax` when integrating with code written around the Gymnax API:

```python
import jax
import popjym

env, env_params = popjym.make_gymnax("LabyrinthEscapeEasy")

reset_key, action_key, step_key = jax.random.split(jax.random.key(0), 3)
observation, state = env.reset(reset_key, env_params)
action = env.action_space(env_params).sample(action_key)
observation, state, reward, done, info = env.step(
    step_key, state, action, env_params
)
```

The default adapter preserves the legacy Gymnax contract:

```text
env, env_params = make_gymnax(name)
reset(key, env_params) -> observation, state
step(key, state, action, env_params)
    -> observation, next_state, reward, done, info
action_space(env_params)
observation_space(env_params)
state_space(env_params)
```

`step` automatically resets completed episodes. `step_env` performs a raw
transition without resetting. `info` includes `terminated`, `truncated`,
`discount`, and `final_observation` (the observation before auto-reset).
The space methods return native POPJym spaces; they do not require Gymnax or
Flax and are not subclasses of Gymnax's space classes.

For Gymnax 1.x's separate termination/truncation returns:

```python
env, params = popjym.make_gymnax("RepeatFirstEasy", api_version="v1")
obs, state = env.reset(jax.random.key(0), params)
obs, state, reward, terminated, truncated, info = env.step(
    jax.random.key(1), state, 0, params
)
```

`get_state`, `get_obs`, `observe`, termination helpers and `discount` accept
the optional parameter argument. `state_space(params)` describes
`get_state(state)`, not the simulator PyTree. In legacy mode `is_terminal`
includes time limits; in `v1` it denotes natural termination, as in Gymnax 1.x.
Use `params.replace(max_steps_in_episode=20)` to impose an earlier time limit.
This cap does not extend the native task horizon or rescale rewards. Change
the native constructor arguments to configure a different task horizon.

## JIT compilation and vectorization

Environment objects contain static configuration only, so their methods can be
closed over directly by `jax.jit`:

```python
import jax
import popjym

env = popjym.make("CountRecallEasy")
reset_fn = jax.jit(env.reset)
step_fn = jax.jit(env.step)

reset_key, action_key, step_key = jax.random.split(jax.random.key(0), 3)
observation, state = reset_fn(reset_key)
action = env.sample_action(action_key)
transition = step_fn(step_key, state, action)
```

Use `jax.vmap` to run independent environments in parallel:

```python
import jax
import popjym

env = popjym.make("BattleshipEasy")
batch_size = 32

reset_key, action_key, step_key = jax.random.split(jax.random.key(1), 3)
reset_keys = jax.random.split(reset_key, batch_size)
action_keys = jax.random.split(action_key, batch_size)
step_keys = jax.random.split(step_key, batch_size)

batched_reset = jax.jit(jax.vmap(env.reset))
batched_sample = jax.jit(jax.vmap(env.sample_action))
batched_step = jax.jit(jax.vmap(env.step))

observations, states = batched_reset(reset_keys)
actions = batched_sample(action_keys)
transitions = batched_step(step_keys, states, actions)
```

## Environments

Each family provides one configurable base class and three fixed difficulty
classes. The table lists the parameters that change across the registered
variants.

| Category | Environment | Easy | Medium | Hard |
|:--|:--|:--|:--|:--|
| Diagnostic | Autoencode | 1 deck | 2 decks | 3 decks |
| Diagnostic | Repeat Previous | 1 deck, `k=4` | 2 decks, `k=32` | 3 decks, `k=64` |
| Diagnostic | Repeat First | 1 deck | 8 decks | 16 decks |
| Diagnostic | Count Recall | 1 deck, colors | 2 decks, suits | 4 decks, ranks |
| Control | Position Only CartPole | 200 steps | 400 steps | 600 steps |
| Control | Velocity Only CartPole | 200 steps | 400 steps | 600 steps |
| Control | Position Only Pendulum | 200 steps | 150 steps | 100 steps |
| Noisy | Noisy Position Only CartPole | `sigma=0.1` | `sigma=0.2` | `sigma=0.3` |
| Noisy | Noisy Position Only Pendulum | `sigma=0.1` | `sigma=0.2` | `sigma=0.3` |
| Noisy | Multiarmed Bandit | 10 arms, 200 steps | 20 arms, 400 steps | 30 arms, 600 steps |
| Game | Higher Lower | 1 deck | 2 decks | 3 decks |
| Game | Battleship | 8 x 8 | 10 x 10 | 12 x 12 |
| Game | Concentration | 1 deck, colors | 2 decks, colors | 1 deck, ranks |
| Game | MineSweeper | 4 x 4, 2 mines | 6 x 6, 6 mines | 8 x 8, 10 mines |
| Navigation | Labyrinth Escape | 10 x 10 | 14 x 14 | 18 x 18 |
| Navigation | Labyrinth Explore | 10 x 10 | 14 x 14 | 18 x 18 |

### Registration and custom configurations

Original POPGym registers environments with Gymnasium IDs such as
`popgym-LabyrinthEscapeEasy-v0`. Because this package does not use Gymnasium's
global registry, its canonical IDs are simply the difficulty class names:

```text
{EnvironmentName}{Easy|Medium|Hard}
```

For example:

```python
import popjym
from popjym.envs.multiarmed_bandit import MultiarmedBandit

fixed = popjym.make("MultiarmedBanditMedium")
custom = MultiarmedBandit(num_bandits=12, episode_length=256)
```

The public environment groups mirror POPGym:

| Group | Contents |
|:--|:--|
| `envs.ALL_BASE` | 16 configurable base classes |
| `envs.ALL_EASY` | 16 Easy classes |
| `envs.ALL_MEDIUM` | 16 Medium classes |
| `envs.ALL_HARD` | 16 Hard classes |
| `envs.ALL` | All 48 fixed difficulty classes |
| `popjym.ENV_REGISTRY` | Mapping from all 48 registered IDs to classes |

List every available ID with:

```python
import popjym

for env_id in sorted(popjym.ENV_REGISTRY):
    print(env_id)
```

The ID is exactly the Python class name, including capitalization. For example,
Velocity Only CartPole is registered as `VelocityOnlyCartPoleEasy`.

## Spaces

The package includes JAX-native `Discrete`, `MultiDiscrete`, `MultiBinary`,
`Box`, and `TupleSpace` implementations. Box supports per-coordinate bounds
and finite sampling of unbounded dimensions; MultiDiscrete supports grids.
All spaces provide `sample`, `contains`, `flat_dim`, and `flatten`:

```python
import jax
import popjym

env = popjym.make("LabyrinthEscapeEasy")
reset_key, action_key = jax.random.split(jax.random.key(2))

observation, state = env.reset(reset_key)
action = env.action_space.sample(action_key)

assert bool(env.observation_space.contains(observation))
assert bool(env.action_space.contains(action))
```

`env.sample_action(key)` is equivalent to `env.action_space.sample(key)`.

## PPO baseline

Install the optional training dependencies (the environment package itself
still only depends directly on JAX):

```bash
uv sync --extra baselines
# alternatively: pip install -e '.[baselines]'
uv run --extra baselines popjym-ppo --env RepeatFirstEasy --memory GRU
```

A short run with explicit output location:

```bash
uv run --extra baselines python -m popjym.baselines.train \
  --env RepeatFirstEasy --memory LRU \
  --total-timesteps 8192 --num-envs 8 --num-steps 128 \
  --num-minibatches 2 --update-epochs 2 --hidden-size 32 \
  --output runs/repeat-first-lru
```

Select any of the 25 models listed by `--help`, including `GRU`, `LSTM`, `LRU`,
`FFM`, `FART`, `FWP`, `S6`, `Stack`, and the attention and delta-rule variants.
`Identity` provides a memory-free control. For windowed models, for example,
pass `--memory Attention --memory-kwargs '{"window_size": 16}'`.
The baseline pins memax to
[`53d9424`](https://github.com/smorad/memax/commit/53d942479e0ae3c65671db1cdb42b2ddafa87b1c),
which exposes `build_named_model`; its Git API differs from the PyPI 0.1.1 release.
Installing this extra requires Git and access to GitHub.

The agent receives a flattened observation, previous action and previous
reward. Discrete inputs are one-hot encoded; start flags clear action/reward
inputs and reset memory. PPO shuffles complete environment sequences, keeps
their initial carries, and backpropagates through `num_steps` transitions.
`num_envs` must divide evenly into `num_minibatches`; `total_timesteps` must
be a multiple of `num_envs * num_steps`.

The trainer uses clipped policy and value objectives, GAE, gradient clipping,
and optional learning-rate annealing. GAE uses the final observation for
time-limit bootstrapping and stops recursion at every episode boundary.
MultiDiscrete policies factor over coordinates. Continuous Box actions use
a scaled tanh Gaussian with the Jacobian in the log probability; entropy is
estimated from fresh reparameterized samples. The critic uses partial agent
inputs, not privileged environment state.

Each run saves `config.json`, `metrics.jsonl`, `model.eqx`, and
`evaluation.json`. A return mean is `null` when a rollout completes no
episodes. Evaluation uses a deterministic policy with fresh memory. Use a
new output directory for each run. Checkpoints contain model weights; they
do not resume optimizer or rollout state.

### W&B logging

Enable optional Weights & Biases logging with the `wandb` extra and `--wandb`:

```bash
uv sync --extra baselines --extra wandb
uv run --extra baselines --extra wandb wandb login
uv run --extra baselines --extra wandb popjym-ppo \
  --env RepeatFirstEasy --memory GRU \
  --wandb --wandb-project popjym --wandb-name repeat-first-gru
```

Use `--wandb-entity YOUR_TEAM` to select a team. W&B is disabled by default.
The only custom metrics sent to W&B are:

- `timesteps`: cumulative environment transitions across all parallel environments.
- `episode_return`: mean undiscounted return of episodes completed in the current
  rollout, plotted against `timesteps` using W&B's
  [custom axis API](https://docs.wandb.ai/models/track/log/customize-logging-axes).

Each PPO update logs `timesteps`. If no episode finishes during that rollout,
`episode_return` is omitted until an observed return is available. `--log-every`
controls console output; W&B records every update. System statistics, console
capture, and code tracking are disabled, and checkpoints remain in the local
output directory. Set `WANDB_MODE=offline` before the training command to save
W&B data locally under `<output>/wandb/` without logging in or uploading.
Runs are finalized on normal completion and on exceptions.

### Python API

Python API and checkpoint evaluation:

```python
import equinox as eqx
import jax
from popjym.baselines.ppo import PPO, PPOConfig
from popjym.baselines.evaluation import evaluate

trainer = PPO(PPOConfig(memory="GRU"))
state = trainer.initialize(jax.random.key(0))
state, metrics = trainer.update(state)  # JIT-compiled rollout and PPO epochs
eqx.tree_serialise_leaves("model.eqx", state.model)
model = eqx.tree_deserialise_leaves("model.eqx", state.model)
results = evaluate(model, trainer.env, jax.random.key(1), num_episodes=8)
```

Recreate the architecture from the saved configuration before loading a
checkpoint in a new process. Hyperparameters are starting defaults; the short
validation runs are not tuned benchmark results for every task/model.

### Temporary reproduction notes (September 7, 2026)

This snapshot records the latest implementation checks and the initial PPO
learning run for future updates. The run used the Equinox/memax baseline implemented here;
it does not reproduce the historical RLlib baseline's published scores.
The exact configuration and measurements are saved in
[ppo-validation.json](docs/ppo-validation.json), and the environment comparison
is documented in the [upstream parity audit](docs/upstream-parity.md).

| Validation | Observed result |
|:--|:--|
| Full suite with optional dependencies (macOS CPU) | 325 tests passed |
| Core-only installation (macOS CPU) | 224 tests passed; 2 optional test modules skipped |
| Core dependency isolation | Imported and tested with Gymnasium, Gymnax, Flax, Equinox, and memax absent |
| POPGym parity | All 48 difficulty variants' spaces/metadata and complete trajectories for all 16 environment families passed differential checks |
| Memory integration | All 25 memax models passed sequence/online equivalence and episode-reset tests |
| PPO updates | Passed with GRU, LSTM, LRU, and FFM across discrete, MultiDiscrete, and continuous actions |
| Packaging and outputs | Wheel/sdist builds, checkpoint round-trip, CLI training, and evaluation completed successfully |
| W&B logging | SDK 0.29.0 offline CLI run recorded only `timesteps` and `episode_return` as custom metrics, with no system-statistics records; disabled/missing-dependency and failure cleanup paths passed tests |

The reported Linux CI failure in MineSweeper was reproduced locally using
aligned NumPy buffers: `jnp.asarray` shared the reference board, so the
reference's mutable step changed the JAX initial state before its own step.
The comparison now takes explicit copies of all synchronized reference arrays.
The added regression fails before that fix and passes afterward. The full-suite
counts above are local verification; they do not represent a new GitHub Actions run.

The W&B smoke run used two environments and two 32-step rollouts. It logged
`timesteps=64` without a return because no episode had ended, then
`timesteps=128` with the mean return of the two completed episodes. Checkpoint
saving, evaluation, and W&B run finalization also completed successfully.

The learning run used **RepeatFirstEasy**, **GRU**, and **seed 0** on CPU
(`TFRT_CPU_0`), with JAX **0.6.2**, Equinox **0.13.8**, Optax **0.2.8**, and
memax commit `53d942479e0ae3c65671db1cdb42b2ddafa87b1c`.

| Training setting | Value |
|:--|:--|
| Environment transitions | 1,048,576 |
| Parallel environments / rollout length | 32 / 128 |
| Hidden size / recurrent layers | 64 / 1 |
| Minibatches / PPO epochs per rollout | 4 / 4 |
| Learning rate | 0.0003, linearly annealed toward zero |
| Discount / GAE lambda | 0.99 / 0.95 |
| PPO clip / value coefficient / entropy coefficient | 0.2 / 0.5 / 0.01 |
| Maximum gradient norm | 0.5 |
| Evaluation | Deterministic policy, fresh memory, the same 64 held-out episode keys before and after training |

| Mean episode return | Before training | After training |
|:--|--:|--:|
| Evaluation (64 episodes) | -0.572917 | **0.602328** |
| Completed episodes in the first / last training rollout | -0.489583 | 0.627451 |

These are single-seed measurements. Multi-seed averages, uncertainty estimates,
and tuned results for the remaining environment/model combinations are still
to be collected.

Reproduce the training run with:

```bash
uv sync --extra baselines --locked
uv run --extra baselines popjym-ppo \
  --env RepeatFirstEasy --memory GRU --seed 0 \
  --total-timesteps 1048576 --num-envs 32 --num-steps 128 \
  --hidden-size 64 --num-layers 1 --num-minibatches 4 --update-epochs 4 \
  --eval-episodes 64 --output runs/repeat-first-gru-reproduction
```

The CLI writes the post-training evaluation to `evaluation.json`. The
before-training score was measured separately with the same model
initialization seed and evaluation keys, using `evaluate` before any updates.

## Project layout

```text
popjym/
├── baselines/
│   ├── README.md
│   ├── agents/
│   │   ├── memory.py
│   │   ├── preprocessing.py
│   │   └── recurrent.py
│   ├── ppo/
│   │   ├── config.py
│   │   ├── state.py
│   │   ├── rollout.py
│   │   ├── advantages.py
│   │   └── trainer.py
│   ├── agent.py          # Compatibility imports
│   ├── evaluation.py
│   ├── tracking.py
│   └── train.py
├── core/
│   ├── deck.py
│   ├── env.py
│   ├── maze.py
│   └── spaces.py
├── envs/
│   ├── autoencode.py
│   ├── battleship.py
│   ├── concentration.py
│   ├── count_recall.py
│   ├── higher_lower.py
│   ├── labyrinth_escape.py
│   ├── labyrinth_explore.py
│   ├── minesweeper.py
│   ├── multiarmed_bandit.py
│   ├── noisy_position_only_cartpole.py
│   ├── noisy_position_only_pendulum.py
│   ├── position_only_cartpole.py
│   ├── position_only_pendulum.py
│   ├── repeat_first.py
│   ├── repeat_previous.py
│   └── velocity_only_cartpole.py
├── wrappers/
│   └── gymnax.py
└── registry.py
```

The package is named `popjym` so it can coexist with the original `popgym`
package. Inside the package, environment files and class names stay aligned
with upstream wherever practical.

The [baseline directory guide](popjym/baselines/README.md) describes the model,
rollout, optimizer, evaluation, and CLI modules and where to extend them.

## Differences from POPGym

| POPGym | POPJym |
|:--|:--|
| Mutable Gymnasium `Env` objects | Explicit functional PyTree state |
| NumPy and Gymnasium runtime | JAX-only runtime dependency |
| Python-side random state | Explicit JAX PRNG keys |
| Gymnasium spaces | Lightweight JAX-native spaces |
| `mazelib` maze generation | Pure JAX random Hunt-and-Kill port |
| Gymnasium-style registered IDs | Exact difficulty class names |

Additional compatibility notes:

- Maze dimensions and task semantics match upstream, but identical integer
  seeds do not produce identical layouts because the PRNGs differ.
- `VelocityOnlyCartPole.reset` returns velocity observations, correcting an
  upstream reset-time position-observation inconsistency.
- Rendering and Gymnasium wrappers are outside this repository's scope.
- The optional Gymnax wrapper automatically resets completed episodes.
- See [the upstream parity audit](docs/upstream-parity.md) for verified logic,
  fixes, retained upstream conventions, and intentional differences.

## Testing

Run the complete test suite:

```bash
uv sync --all-extras --locked
uv run --no-sync pytest
```

Generate a terminal coverage report with:

```bash
uv run --no-sync pytest --cov=popjym --cov-report=term-missing
```

The suite checks JIT-compiled `reset` and `step` for all 48 registered
environments, `vmap` support across all 16 families, PRNG determinism, complete
episode behavior, game initialization constraints, maze connectivity, and
package builds. Dedicated wrapper tests cover Gymnax-style JIT, batching,
spaces, `done` conversion, and automatic reset.
With the `reference` extra, differential tests compare all difficulty spaces
and complete trajectories for every family to POPGym. With `baselines`, tests
check sequence/online equivalence and resets for every memory model, GAE at
episode boundaries, PPO updates for every action-space kind, and checkpoints.
`uv sync` followed by `uv run pytest` runs the core suite without optional
packages; baseline and reference tests then skip.

## Citation

If you use these environments in academic work, please cite the original
[POPGym paper](https://openreview.net/forum?id=chDrutUTs0K):

```bibtex
@inproceedings{
  morad2023popgym,
  title={POPGym: Benchmarking Partially Observable Reinforcement Learning},
  author={Steven Morad and Ryan Kortvelesy and Matteo Bettini and Stephan Liwicki and Amanda Prorok},
  booktitle={The Eleventh International Conference on Learning Representations},
  year={2023},
  url={https://openreview.net/forum?id=chDrutUTs0K}
}
```

## License

This project is distributed under the [MIT License](LICENSE) and retains the
original POPGym copyright notice.
