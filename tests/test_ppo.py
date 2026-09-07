import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import jax
import jax.numpy as jnp
import numpy as np
import pytest

eqx = pytest.importorskip("equinox")
pytest.importorskip("memax.equinox.train_utils")
from popjym.baselines.agents import RecurrentActorCritic, MEMORY_MODELS
from popjym.baselines.ppo import PPO, PPOConfig
from popjym.baselines.ppo.advantages import compute_gae
from popjym.baselines.evaluation import evaluate
from popjym.envs.multiarmed_bandit import MultiarmedBandit
import popjym


def test_gae_bootstraps_truncations_without_crossing_episodes():
    rewards = jnp.array([1.0, 100.0, 2.0])
    values = jnp.array([3.0, 4.0, 5.0])
    next_values = jnp.array([10.0, 999.0, 7.0])
    term = jnp.array([False, True, False])
    trunc = jnp.array([True, False, False])
    adv, targets = compute_gae(rewards, values, next_values, term, trunc, 0.9, 0.95)
    np.testing.assert_allclose(adv, [7.0, 96.0, 3.3], atol=1e-5)
    np.testing.assert_allclose(targets, [10.0, 100.0, 8.3], atol=1e-5)


@pytest.mark.parametrize("memory", MEMORY_MODELS)
def test_memory_sequence_matches_online_and_resets(memory):
    env = popjym.make("RepeatFirstEasy")
    agent = RecurrentActorCritic(
        env.observation_space,
        env.action_space,
        key=jax.random.key(1),
        memory=memory,
        hidden_size=16,
    )
    x = jax.random.normal(jax.random.key(2), (6, 9))
    starts = jnp.array([True, False, False, True, False, False])
    full = eqx.filter_jit(agent)
    _, policies, values = full(agent.initialize_carry(), x, starts)

    def online(carry, pair):
        xi, start = pair
        carry, pi, vi = agent(carry, xi[None], start[None])
        return carry, (pi[0], vi[0])

    _, (step_policies, step_values) = eqx.filter_jit(
        lambda h: jax.lax.scan(online, h, (x, starts))
    )(agent.initialize_carry())
    np.testing.assert_allclose(step_policies, policies, rtol=1e-3, atol=2e-5)
    np.testing.assert_allclose(step_values, values, rtol=1e-3, atol=2e-4)
    _, reset_policies, reset_values = full(agent.initialize_carry(), x[3:], starts[3:])
    np.testing.assert_allclose(reset_policies, policies[3:], rtol=1e-3, atol=2e-5)
    np.testing.assert_allclose(reset_values, values[3:], rtol=1e-3, atol=2e-4)


@pytest.mark.parametrize(
    "env_id,memory",
    [
        ("RepeatFirstEasy", "GRU"),
        ("CountRecallEasy", "LSTM"),
        ("AutoencodeEasy", "LRU"),
        ("BattleshipEasy", "FFM"),
        ("PositionOnlyPendulumEasy", "GRU"),
    ],
)
def test_ppo_updates_parameters_and_preserves_valid_actions(env_id, memory, tmp_path):
    cfg = PPOConfig(
        env_id=env_id,
        memory=memory,
        num_envs=2,
        num_steps=4,
        num_minibatches=2,
        update_epochs=1,
        total_timesteps=16,
        hidden_size=16,
    )
    trainer = PPO(cfg)
    state = trainer.initialize(jax.random.key(0))
    original_weights = state.model.actor.weight
    for _ in range(2):
        state, metrics = trainer.update(state)
        assert all(np.isfinite(x).all() for x in jax.tree.leaves(metrics))
    assert int(metrics["timesteps"]) == 16
    assert not np.array_equal(original_weights, state.model.actor.weight)
    assert bool(
        jax.vmap(trainer.env.observation_space.contains)(state.runner.observation).all()
    )
    checkpoint = tmp_path / "model.eqx"
    eqx.tree_serialise_leaves(checkpoint, state.model)
    loaded = eqx.tree_deserialise_leaves(
        checkpoint, trainer.initialize(jax.random.key(0)).model
    )
    np.testing.assert_array_equal(loaded.actor.weight, state.model.actor.weight)


def test_truncation_resets_and_reports_complete_episodes():
    env = MultiarmedBandit(num_bandits=3, episode_length=2)
    trainer = PPO(
        PPOConfig(
            num_envs=2,
            num_steps=4,
            num_minibatches=1,
            update_epochs=1,
            total_timesteps=8,
            hidden_size=8,
        ),
        env,
    )
    state, metrics = trainer.update(trainer.initialize(jax.random.key(10)))
    assert int(metrics["completed_episodes"]) == 4
    assert int(metrics["episode_length_mean"]) == 2
    assert bool(state.runner.starts.all())
    results = evaluate(state.model, env, jax.random.key(20), 2)
    np.testing.assert_array_equal(results["lengths"], [2, 2])


def test_continuous_actions_and_log_density_are_consistent():
    env = popjym.make("PositionOnlyPendulumEasy")
    model = RecurrentActorCritic(
        env.observation_space, env.action_space, key=jax.random.key(0), hidden_size=8
    )
    policies = jnp.array([[-20.0], [0.0], [20.0]])
    actions, raw, lp = jax.vmap(model.sample)(
        policies, jax.random.split(jax.random.key(1), 3)
    )
    assert bool(jax.vmap(env.action_space.contains)(actions).all())
    np.testing.assert_allclose(model.log_prob(policies, raw), lp)
    assert np.isfinite(lp).all()


def test_invalid_sequence_minibatch_config():
    with pytest.raises(ValueError, match="whole sequences"):
        PPOConfig(num_envs=3, num_minibatches=2)


@pytest.mark.parametrize("track", [False, True])
def test_cli_logs_only_timesteps_and_completed_episode_returns(
    track, monkeypatch, tmp_path
):
    from popjym.baselines.train import main

    run = MagicMock()
    run.__enter__.return_value = run
    sdk = SimpleNamespace(init=Mock(return_value=run), Settings=Mock())
    monkeypatch.setitem(sys.modules, "wandb", sdk if track else None)
    args = [
        "--env",
        "RepeatFirstEasy",
        "--memory",
        "GRU",
        "--num-envs",
        "2",
        "--num-steps",
        "32",
        "--total-timesteps",
        "128",
        "--num-minibatches",
        "1",
        "--update-epochs",
        "1",
        "--hidden-size",
        "8",
        "--eval-episodes",
        "1",
        "--log-every",
        "3",
        "--output",
        str(tmp_path),
    ]
    if track:
        args.extend(
            [
                "--wandb",
                "--wandb-project",
                "test-project",
                "--wandb-entity",
                "test-team",
                "--wandb-name",
                "test-run",
            ]
        )
    main(args)
    metrics = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["timesteps"] for row in metrics] == [64, 128]
    assert metrics[0]["completed_episodes"] == 0
    assert metrics[0]["episode_return_mean"] is None
    assert metrics[1]["completed_episodes"] == 2
    assert (tmp_path / "model.eqx").is_file()
    assert (tmp_path / "evaluation.json").is_file()
    if track:
        run.log.assert_has_calls(
            [
                call({"timesteps": 64}),
                call(
                    {
                        "timesteps": 128,
                        "episode_return": metrics[1]["episode_return_mean"],
                    }
                ),
            ]
        )
        assert run.log.call_count == 2
        run.define_metric.assert_has_calls(
            [
                call("timesteps"),
                call("episode_return", step_metric="timesteps"),
            ]
        )
        options = sdk.init.call_args.kwargs
        assert options["project"] == "test-project"
        assert options["entity"] == "test-team"
        assert options["name"] == "test-run"
        assert options["dir"] == str(tmp_path)
        run.__exit__.assert_called_once_with(None, None, None)
    else:
        sdk.init.assert_not_called()
