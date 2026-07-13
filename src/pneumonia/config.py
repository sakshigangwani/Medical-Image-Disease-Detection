"""Configuration loading.

Configs are plain YAML merged with OmegaConf. A child config may declare
``defaults: <path>`` to inherit from a base config (typically
``configs/default.yaml``); the child's keys override the base's.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List

from omegaconf import DictConfig, OmegaConf


def load_config(path: str | Path, overrides: List[str] | None = None) -> DictConfig:
    """Load a YAML config, resolving a single-level ``defaults`` inheritance.

    Parameters
    ----------
    path:
        Path to the YAML config to load.
    overrides:
        Optional list of dotlist overrides, e.g. ``["optim.epochs=5", "seed=0"]``.
    """
    path = Path(path)
    cfg = OmegaConf.load(path)

    base_path = cfg.pop("defaults", None) if isinstance(cfg, DictConfig) else None
    if base_path is not None:
        base = OmegaConf.load(base_path)
        cfg = OmegaConf.merge(base, cfg)

    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))

    OmegaConf.resolve(cfg)
    return cfg  # type: ignore[return-value]


def to_container(cfg: DictConfig) -> dict[str, Any]:
    """Convert an OmegaConf config to a plain, serializable dict."""
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
