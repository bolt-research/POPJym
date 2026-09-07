"""Optional W&B run lifecycle for the training CLI."""

from contextlib import contextmanager


@contextmanager
def wandb_run(
    *, enabled=False, project="popjym", entity=None, name=None, directory=None
):
    """Track returns against environment transitions; finish on success or error."""
    if not enabled:
        yield None
        return

    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "W&B logging requires the wandb extra: "
            "uv sync --extra baselines --extra wandb "
            "(or pip install -e '.[baselines,wandb]')."
        ) from exc

    with wandb.init(
        project=project,
        entity=entity,
        name=name,
        dir=str(directory) if directory is not None else None,
        settings=wandb.Settings(
            console="off",
            x_disable_stats=True,
            disable_code=True,
            disable_git=True,
        ),
    ) as run:
        run.define_metric("timesteps")
        run.define_metric("episode_return", step_metric="timesteps")
        yield run
