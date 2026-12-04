"""W&B helpers for the W2 experiments: fixed run ids and offline logging.

Runs can be logged without a W&B account (``mode="offline"``). Because every run id is
fixed in advance, the link of each run is known before anything is uploaded and becomes
valid once someone with access to the team runs ``wandb sync`` on the offline folders.
"""
import os


def run_id(prefix: str, *parts) -> str:
    """Build a W&B-safe run id such as ``w2syn-v1-stat-learned-r0p1-m0p25``."""
    raw = "-".join([prefix, *[str(p) for p in parts]])
    return raw.replace(".", "p").replace(" ", "")


def run_url(cfg: dict, rid: str) -> str:
    """URL the run will have on W&B once it has been synced."""
    wb = cfg["wandb"]
    return f"https://wandb.ai/{wb['entity']}/{wb['project']}/runs/{rid}"


def init_run(cfg: dict, rid: str, name: str, extra_tags=(), mode: str = "offline", config: dict = None):
    """Start a W&B run with a fixed id, or return None when ``mode`` is ``off``.

    Args:
        cfg: Experiment config with ``wandb.entity``, ``wandb.project`` and ``wandb.tags``.
        rid: Fixed run id.
        name: Display name of the run.
        extra_tags: Tags added to the config tags.
        mode: ``off`` (no logging), ``offline`` (write to ./wandb, sync later) or ``online``.
        config: Run config to store; defaults to ``cfg``.

    Returns:
        A ``wandb.Run`` or None.
    """
    if mode == "off":
        return None
    import wandb

    if mode == "offline":
        os.environ["WANDB_MODE"] = "offline"
    wb = cfg["wandb"]
    return wandb.init(entity=wb["entity"], project=wb["project"], id=rid, name=name,
                      tags=list(wb["tags"]) + list(extra_tags), config=config or cfg,
                      resume="allow")
