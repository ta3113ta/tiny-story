"""Checkpoint save / load helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

from tiny_story.model import Transformer


def save_checkpoint(
    path: Path | str,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    step: int,
    best_val_loss: float,
    config: dict[str, Any],
    seed: int | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "config": config,
        "seed": seed,
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: Path | str,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    return torch.load(path, map_location=map_location, weights_only=False)


# Matches the original notebook / baseline.yaml architecture.
DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    "vocab_size": 50304,
    "context_length": 128,
    "emb_dim": 192,
    "n_heads": 3,
    "n_blocks": 3,
    "dropout": 0.1,
    "mlp_type": "swiglu",
}


def model_config_from_checkpoint(ckpt: dict[str, Any]) -> dict[str, Any]:
    """Prefer embedded config; fall back to legacy defaults."""
    if "config" in ckpt and isinstance(ckpt["config"], dict):
        cfg = ckpt["config"]
        if "model" in cfg and isinstance(cfg["model"], dict):
            model_cfg = dict(DEFAULT_MODEL_CONFIG)
            model_cfg.update(cfg["model"])
            return model_cfg
        # Flat config (Hub export / older style)
        keys = (
            "vocab_size",
            "context_length",
            "emb_dim",
            "n_heads",
            "n_blocks",
            "dropout",
            "mlp_type",
        )
        if any(k in cfg for k in keys):
            model_cfg = dict(DEFAULT_MODEL_CONFIG)
            model_cfg.update({k: cfg[k] for k in keys if k in cfg})
            return model_cfg
    # Pre-refactor checkpoints (no config key)
    return dict(DEFAULT_MODEL_CONFIG)


def build_model_from_checkpoint(
    path: Path | str,
    map_location: str | torch.device = "cpu",
) -> tuple[Transformer, dict[str, Any]]:
    """Load weights and rebuild the model from the checkpoint config."""
    ckpt = load_checkpoint(path, map_location=map_location)
    model_cfg = model_config_from_checkpoint(ckpt)
    model = Transformer.from_config(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt


def write_run_meta(run_dir: Path, config: dict[str, Any]) -> None:
    """Persist the resolved config next to checkpoints for reproducibility."""
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "config.json"
    meta_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
