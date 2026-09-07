"""Command-line training: ``python -m popjym.baselines.train --help``."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import equinox as eqx
import jax

from popjym.baselines.agents.memory import MEMORY_MODELS
from popjym.baselines.ppo import PPO, PPOConfig
from popjym.baselines.evaluation import evaluate
from popjym.baselines.tracking import wandb_run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = PPOConfig()
    parser.add_argument("--env", dest="env_id", default=defaults.env_id)
    parser.add_argument("--memory", choices=MEMORY_MODELS, default=defaults.memory)
    for name in (
        "seed",
        "total_timesteps",
        "num_envs",
        "num_steps",
        "num_minibatches",
        "update_epochs",
        "hidden_size",
        "num_layers",
    ):
        parser.add_argument(
            "--" + name.replace("_", "-"), type=int, default=getattr(defaults, name)
        )
    for name in (
        "learning_rate",
        "gamma",
        "gae_lambda",
        "clip_eps",
        "value_coef",
        "entropy_coef",
        "max_grad_norm",
    ):
        parser.add_argument(
            "--" + name.replace("_", "-"), type=float, default=getattr(defaults, name)
        )
    parser.add_argument(
        "--anneal-lr", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--memory-kwargs",
        type=json.loads,
        default=None,
        help='Memory-layer options as JSON, e.g. {"window_size": 16}',
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument(
        "--wandb", action="store_true", help="Log timesteps and episode_return to W&B"
    )
    parser.add_argument("--wandb-project", default="popjym")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-name", default=None)
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    eval_episodes, log_every = args.pop("eval_episodes"), args.pop("log_every")
    memory_kwargs = args.pop("memory_kwargs")
    tracking = {
        "enabled": args.pop("wandb"),
        "project": args.pop("wandb_project"),
        "entity": args.pop("wandb_entity"),
        "name": args.pop("wandb_name"),
    }
    if eval_episodes < 1 or log_every < 1:
        parser.error("eval-episodes and log-every must be positive")
    if memory_kwargs is not None and not isinstance(memory_kwargs, dict):
        parser.error("memory-kwargs must be a JSON object")
    config = PPOConfig(**args)
    output = (
        output
        or Path("runs")
        / f"{config.env_id}-{config.memory}-{config.seed}-{time.time_ns()}"
    )
    output.mkdir(parents=True, exist_ok=True)
    # Explicit directories may be reused accidentally; never erase old runs.
    config_path = output / "config.json"
    with config_path.open("x") as handle:
        json.dump({**asdict(config), "memory_kwargs": memory_kwargs}, handle, indent=2)
    with wandb_run(directory=output, **tracking) as run:
        trainer = PPO(config, memory_kwargs=memory_kwargs)
        state = trainer.initialize(jax.random.key(config.seed))
        started = time.monotonic()
        with (output / "metrics.jsonl").open("x") as handle:
            for update in range(config.num_updates):
                state, metrics = trainer.update(state)
                metrics = {k: v.item() for k, v in jax.device_get(metrics).items()}
                metrics["elapsed_seconds"] = time.monotonic() - started
                metrics["steps_per_second"] = (
                    metrics["timesteps"] / metrics["elapsed_seconds"]
                )
                # A rollout with no completed episode has no observed return mean.
                if metrics["completed_episodes"] == 0:
                    metrics["episode_return_mean"] = metrics["episode_length_mean"] = (
                        None
                    )
                line = json.dumps(metrics, allow_nan=False)
                handle.write(line + "\n")
                handle.flush()
                if run is not None:
                    logged = {"timesteps": metrics["timesteps"]}
                    if metrics["completed_episodes"] > 0:
                        logged["episode_return"] = metrics["episode_return_mean"]
                    run.log(logged)
                if (update + 1) % log_every == 0 or update + 1 == config.num_updates:
                    print(line, flush=True)
        eqx.tree_serialise_leaves(output / "model.eqx", state.model)
        result = evaluate(
            state.model,
            trainer.env,
            jax.random.fold_in(jax.random.key(config.seed), 1),
            eval_episodes,
        )
        result = {k: v.tolist() for k, v in jax.device_get(result).items()}
        (output / "evaluation.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    print(f"Saved model and results to {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
