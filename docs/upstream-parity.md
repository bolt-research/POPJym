# POPGym parity audit

Reference: [POPGym commit 410d5aa](https://github.com/proroklab/popgym/tree/410d5aa626dae8024f498354d8781a0d1870c399)
(version 1.0.7), inspected September 7, 2026. The optional `reference` extra
installs POPGym 1.0.7 and mazelib for executable differential tests.

## Corrections and completed interfaces

| Area | Change |
| --- | --- |
| CartPole | Position observation bounds now use the separate position and angle thresholds, as upstream. Full state bounds retain unbounded velocities. |
| Maze generation | Replaced depth-first generation with mazelib's default random Hunt-and-Kill walk/hunt procedure, including its finite hunt budget. |
| Maze observations | Match upstream's clipped local view with bottom/right padding at square-grid boundaries. |
| LabyrinthExplore | Keep the unused exit closed, matching mazelib/POPGym; the extra free exit previously changed exploration rewards and completion. |
| Privileged state | Added `state_space/get_state` for all families, including card counts/history, boards, faces, full control observations, and explored maze cells. |
| Observation recovery | Added `get_obs` with the actual last observation, preserving noise and Concentration's transient revealed cards. |
| Metadata | Added observability level, previous-action requirement, names, dimensions, elapsed steps, termination/truncation queries, and bootstrap discounts. |
| Spaces | Support array bounds, unbounded Box sampling, multidimensional MultiDiscrete, MultiBinary, tuple indexing, and one-hot flattening. Membership rejects wrong shapes and fractional categorical values. |
| Gymnax adapter | Expose state/observation helpers, honor earlier parameter time limits, preserve final observations, and support explicit legacy/1.x signatures. |

## What is compared

`tests/test_upstream_parity.py` checks observation, action and privileged state
spaces plus observability metadata for all 48 difficulty classes. For every
one of the 16 families, it synchronizes the NumPy reference's initial deck,
board, maze, or physical state into the JAX state, then compares complete
trajectories through an episode boundary. Stochastic bandit draws and sensor
noise are synchronized too. Comparisons cover observations, rewards, both
termination flags, privileged state, and transition info. Floating-point
control dynamics use tolerances for float32 arithmetic.

The initial arrays are explicitly copied with `jnp.array(..., copy=True)`.
On CPU, `jnp.asarray` can share an aligned NumPy buffer with the mutable
reference environment. This caused a Linux CI failure in MineSweeper: the
reference's first clear-square move also changed the JAX initial board to
VIEWED, making the native step report the repeated-square penalty
(`-0.04166667`) instead of the first-visit reward (`0.07142857`). A regression
test uses aligned buffers to reproduce this independently of host allocation
and verifies that reference mutations cannot change the synchronized state.

| Families | Verified behavior |
| --- | --- |
| Autoencode | Watch/play transition, reverse recall, blank play observations, terminal last card, normalized reward. |
| RepeatFirst / RepeatPrevious | Initial suit, lag warm-up, card order, reward denominators, padded history and remaining-suit fractions. |
| CountRecall / HigherLower | Query counts before the next deal; rank ties, prediction direction and rank counts. |
| Battleship / MineSweeper | Repeated guesses, board updates, success/failure reward scaling and ending conditions. |
| Concentration | Transient card reveals, duplicate flips, matching pairs, face-up state and completion. |
| MultiarmedBandit | Bernoulli payouts, normalized rewards, horizon and latent probabilities. |
| CartPole variants | Euler physics, partial observations, clipping/noise, reward scale and threshold termination. |
| Pendulum variants | Clipped torque, dynamics, reward transform, noisy partial observations and time limits. |
| LabyrinthEscape / Explore | Movement, views, explored cells, goal/exploration rewards and ending conditions on a shared grid. |

Native tests additionally check generated maze connectivity, game setup
invariants, JIT/vmap behavior, complete episodes and reset determinism. The
parity tests synchronize layouts; they do not assert seed-by-seed equivalence
between JAX and NumPy/Python random generators.

## Preserved conventions and intentional differences

- **Functional API:** native `reset(key)` returns observation and simulator
  state; `step(key, state, action)` returns six values and does not auto-reset.
  Reset-only NumPy metadata (e.g. rendered maze strings and card labels) is
  not included in this two-value reset contract.
- **VelocityOnlyCartPole reset:** upstream mistakenly returns position
  coordinates on reset and velocities on step. POPJym consistently returns
  velocities. A dedicated native test protects this correction.
- **Maze horizon:** upstream ends at `max_episode_length - 1` transitions.
  This convention is preserved instead of silently changing benchmark length.
- **Rectangular maze views:** upstream interchanges height/width clipping
  limits. POPJym uses the correct axis limits; all registered maze tasks are
  square, where the observations match exactly.
- **Randomness:** layouts/card permutations and noise samples differ for the
  same integer seed because JAX, NumPy and Python use different PRNGs. The
  original random Hunt-and-Kill finite-budget behavior is retained; it is
  not replaced with a different perfect-maze distribution.
- **Privileged state vs simulator state:** `state_space` describes the POPGym
  feature returned by `get_state`. It does not describe the entire simulator
  PyTree, even through the Gymnax adapter. Some upstream privileged features
  (e.g. explored-only maze grids) are not complete simulator states.
- **Gymnax spaces:** wrapper space methods return JAX-native POPJym spaces,
  rather than Gymnax class instances. Consumers that dispatch with concrete
  Gymnax `isinstance` checks need to use the native space types instead.
- **Finished episodes:** callers must reset before further native steps.
  Post-terminal Gymnasium warning/reward behavior is outside this contract.
- **Invalid lag configuration:** RepeatPrevious requires `1 <= k < num_cards`;
  zero/negative lags are rejected rather than using upstream's ambiguous
  Python negative-index behavior. Registered difficulty settings are unchanged.
- **PPO:** the Equinox/memax baseline is a new trainer, not a numerical port
  of POPGym's historical RLlib training stack.

Run all reference checks with:

```bash
uv sync --all-extras --locked
uv run --no-sync pytest tests/test_upstream_parity.py
```

## PPO validation run

The [saved validation summary](ppo-validation.json) records a CPU run using
JAX 0.6.2, Equinox 0.13.8, Optax 0.2.8 and the pinned memax commit. With the
default configuration, seed 0, and 1,048,576 training transitions on
RepeatFirstEasy, deterministic evaluation on the same 64 held-out episode
keys improved from **-0.572917** before training to **0.602328** after training.
The last on-policy rollout's mean completed-episode return was **0.627451**.
This is a single-seed implementation check, not an aggregate benchmark result.

```bash
uv run --extra baselines popjym-ppo --env RepeatFirstEasy --memory GRU \
  --total-timesteps 1048576 --eval-episodes 64 --seed 0
```
