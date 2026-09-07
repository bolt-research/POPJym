# Baseline directory guide

The baseline code is organized around reusable agents and the PPO training
stages. Training is launched through `train.py`; evaluation is shared in
`evaluation.py`.

```text
baselines/
├── README.md
├── __init__.py
├── agents/
│   ├── __init__.py       # Public agent exports
│   ├── memory.py         # memax model names and trunk construction
│   ├── preprocessing.py  # Observation + previous action/reward encoding
│   └── recurrent.py      # Equinox actor-critic and action distributions
├── ppo/
│   ├── __init__.py       # Public PPO exports
│   ├── config.py         # PPOConfig defaults and validation
│   ├── state.py          # RunnerState, Transition, TrainState PyTrees
│   ├── rollout.py        # Parallel sampling, auto-reset, bootstrap values
│   ├── advantages.py     # GAE with termination/truncation handling
│   └── trainer.py        # Initialization, clipped losses, Optax updates
├── evaluation.py         # Complete episodes with fresh recurrent state
├── tracking.py           # Optional W&B run lifecycle and metric axes
├── train.py              # CLI, training loop, metrics, checkpoints
└── agent.py              # Compatibility imports for the original agent API
```

## Execution flow

1. `train.py` parses arguments into `PPOConfig` and constructs `PPO`.
2. `PPO.initialize` builds the recurrent agent and optimizer, then resets the
   environments and memory.
3. `ppo/rollout.py` collects continuous sequences in parallel. It evaluates
   successor observations before auto-reset to retain time-limit bootstraps.
4. `ppo/advantages.py` computes advantages and value targets.
5. `PPO.update` in `ppo/trainer.py` optimizes complete sequence minibatches.
6. `train.py` writes metrics and weights, then calls `evaluation.evaluate`.

## Where to make changes

| Change | Module |
|:--|:--|
| Select/configure a memax memory model | `agents/memory.py` |
| Change the policy/value network or action distribution | `agents/recurrent.py` |
| Change observation and previous-action/reward features | `agents/preprocessing.py` |
| Change PPO defaults or validate a new hyperparameter | `ppo/config.py` |
| Add data carried between sampling/training steps | `ppo/state.py` |
| Change environment sampling or bootstrap handling | `ppo/rollout.py` |
| Change advantage estimation | `ppo/advantages.py` |
| Change the PPO objective or optimizer | `ppo/trainer.py` |
| Change evaluation behavior | `evaluation.py` |
| Configure optional W&B runs and metric axes | `tracking.py` |
| Add CLI options, logging, or run outputs | `train.py` |

Additional algorithms can live alongside `ppo/` and reuse `agents/` and
`evaluation.py`. Run artifacts are written to `runs/` at the project root by
default, or to the directory supplied with `--output`.

## Imports and commands

```python
from popjym.baselines.agents import MEMORY_MODELS, RecurrentActorCritic
from popjym.baselines.ppo import PPO, PPOConfig
from popjym.baselines.evaluation import evaluate
```

Existing imports from `popjym.baselines.agent` and
`from popjym.baselines.ppo import PPO, PPOConfig, evaluate` continue to work.
The original training commands are also retained:

```bash
uv run --extra baselines popjym-ppo --env RepeatFirstEasy --memory GRU
uv run --extra baselines python -m popjym.baselines.train --help
# Optional W&B: only timesteps and completed-episode mean return
uv run --extra baselines --extra wandb popjym-ppo \
  --env RepeatFirstEasy --memory GRU --wandb --wandb-project popjym
```

Install the `baselines` extra before importing agents or trainers. Importing
`popjym` or `popjym.baselines` itself does not load optional training libraries.
See the [project README](../../README.md) for training settings and the recorded
validation results.
