# POPGym in JAX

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

> **Scope:** environments and the core utilities required to run them. This
> repository does not include baselines, models, training algorithms, or
> Gymnasium wrappers.

## Highlights

- **16 environment families** with Easy, Medium, and Hard variants: 48
  registered environments in total.
- **JAX-native state:** every episode state is an explicit PyTree.
- **Pure functional API:** randomness is controlled with explicit PRNG keys.
- **Compilation and batching:** `reset` and `step` work with `jax.jit` and
  `jax.vmap`.
- **Gymnax-compatible adapter:** optional five-value steps, parameter arguments,
  and automatic reset without adding Gymnax as a dependency.
- **Minimal runtime:** JAX is the only direct dependency; Gymnasium, Gymnax,
  and `mazelib` are not required.
- **Familiar organization:** environment modules and registration groups follow
  the structure of the original POPGym repository.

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
pip install "popgym-jax @ git+https://github.com/bolt-research/POPJym.git"
```

For GPU or TPU support, install the appropriate JAX build by following the
[official JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

## Quick start

Create a registered difficulty variant and run one transition:

```python
import jax
import popgym_jax

env = popgym_jax.make("RepeatPreviousEasy")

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

## Gymnax-compatible API

Use `make_gymnax` when integrating with code written around the Gymnax API:

```python
import jax
import popgym_jax

env, env_params = popgym_jax.make_gymnax("LabyrinthEscapeEasy")

reset_key, action_key, step_key = jax.random.split(jax.random.key(0), 3)
observation, state = env.reset(reset_key, env_params)
action = env.action_space(env_params).sample(action_key)
observation, state, reward, done, info = env.step(
    step_key, state, action, env_params
)
```

The adapter follows the commonly used Gymnax contract:

```text
env, env_params = make_gymnax(name)
reset(key, env_params) -> observation, state
step(key, state, action, env_params)
    -> observation, next_state, reward, done, info
action_space(env_params)
observation_space(env_params)
```

As in Gymnax, `step` automatically resets the environment when `done` is true.
The returned `info` still contains separate `terminated` and `truncated` flags.
`env_params` describes the fixed environment configuration; construct the base
class directly when custom parameters are needed. The adapter implements the
protocol using JAX only, so installing Gymnax or Flax is not required.

## JIT compilation and vectorization

Environment objects contain static configuration only, so their methods can be
closed over directly by `jax.jit`:

```python
import jax
import popgym_jax

env = popgym_jax.make("CountRecallEasy")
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
import popgym_jax

env = popgym_jax.make("BattleshipEasy")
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
import popgym_jax
from popgym_jax.envs.multiarmed_bandit import MultiarmedBandit

fixed = popgym_jax.make("MultiarmedBanditMedium")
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
| `popgym_jax.ENV_REGISTRY` | Mapping from all 48 registered IDs to classes |

List every available ID with:

```python
import popgym_jax

for env_id in sorted(popgym_jax.ENV_REGISTRY):
    print(env_id)
```

The ID is exactly the Python class name, including capitalization. For example,
Velocity Only CartPole is registered as `VelocityOnlyCartPoleEasy`.

## Spaces

The package includes lightweight JAX-native `Discrete`, `MultiDiscrete`, `Box`,
and `TupleSpace` implementations:

```python
import jax
import popgym_jax

env = popgym_jax.make("LabyrinthEscapeEasy")
reset_key, action_key = jax.random.split(jax.random.key(2))

observation, state = env.reset(reset_key)
action = env.action_space.sample(action_key)

assert bool(env.observation_space.contains(observation))
assert bool(env.action_space.contains(action))
```

`env.sample_action(key)` is equivalent to `env.action_space.sample(key)`.

## Project layout

```text
popgym_jax/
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

The package is named `popgym_jax` so it can coexist with the original `popgym`
package. Inside the package, environment files and class names stay aligned
with upstream wherever practical.

## Differences from POPGym

| POPGym | POPGym in JAX |
|:--|:--|
| Mutable Gymnasium `Env` objects | Explicit functional PyTree state |
| NumPy and Gymnasium runtime | JAX-only runtime dependency |
| Python-side random state | Explicit JAX PRNG keys |
| Gymnasium spaces | Lightweight JAX-native spaces |
| `mazelib` maze generation | Pure JAX randomized depth-first maze generation |
| Gymnasium-style registered IDs | Exact difficulty class names |

Additional compatibility notes:

- Maze dimensions and task semantics match upstream, but identical integer
  seeds do not produce identical layouts because the generator is different.
- `VelocityOnlyCartPole.reset` returns velocity observations, correcting an
  upstream reset-time position-observation inconsistency.
- Rendering, Gymnasium wrappers, baselines, and training code are outside this
  repository's scope.
- The optional Gymnax wrapper combines termination and truncation into `done`
  and automatically resets completed episodes, matching Gymnax step behavior.

## Testing

Run the complete test suite:

```bash
uv run pytest
```

Generate a terminal coverage report with:

```bash
uv run pytest --cov=popgym_jax --cov-report=term-missing
```

The suite checks JIT-compiled `reset` and `step` for all 48 registered
environments, `vmap` support across all 16 families, PRNG determinism, complete
episode behavior, game initialization constraints, maze connectivity, and
package builds. Dedicated wrapper tests cover Gymnax-style JIT, batching,
spaces, `done` conversion, and automatic reset.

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
