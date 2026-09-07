import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from popjym.baselines.tracking import wandb_run


def test_disabled_tracking_does_not_require_wandb(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    with wandb_run() as run:
        assert run is None


def test_enabled_tracking_reports_missing_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    with pytest.raises(ImportError, match="uv sync --extra baselines --extra wandb"):
        with wandb_run(enabled=True):
            pytest.fail("Tracking must not proceed without the requested SDK")


def test_tracking_finishes_failed_runs(monkeypatch):
    run = MagicMock()
    run.__enter__.return_value = run
    sdk = SimpleNamespace(init=Mock(return_value=run), Settings=Mock())
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    error = RuntimeError("training failed")
    with pytest.raises(RuntimeError, match="training failed"):
        with wandb_run(enabled=True):
            raise error
    run.__exit__.assert_called_once()
    assert run.__exit__.call_args.args[:2] == (RuntimeError, error)
