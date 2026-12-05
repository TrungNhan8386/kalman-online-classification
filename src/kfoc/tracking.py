def init_run(cfg: dict, enabled: bool = True, name: str = None, run_id: str = None):
    """Start a W&B run that logs the full config, or return None when disabled.

    Args:
        cfg: Experiment config; ``cfg["wandb"]`` holds ``entity``, ``project`` and ``tags``.
        enabled: Set False to run without W&B (e.g. smoke tests).
        name: Optional run name.
        run_id: Optional fixed run id, so the run URL is known before the run is synced
            (useful with ``WANDB_MODE=offline`` followed by ``wandb sync``).

    Returns:
        A ``wandb.Run`` object, or None.
    """
    if not enabled:
        return None
    import wandb

    wb = cfg.get("wandb", {})
    return wandb.init(entity=wb.get("entity"), project=wb.get("project"), tags=wb.get("tags"),
                      config=cfg, name=name, id=run_id)


def run_url(cfg: dict, run_id: str) -> str:
    """URL of a run in the team's W&B project, built from its id (valid once synced)."""
    wb = cfg.get("wandb", {})
    base = wb.get("base_url", "https://forge.coreweave.com/wandb")
    return f"{base}/{wb.get('entity')}/{wb.get('project')}/runs/{run_id}"


def log(run, metrics: dict, step: int = None) -> None:
    """Log metrics to W&B if a run is active."""
    if run is not None:
        run.log(metrics, step=step)
