"""
Upload model-only weights to Hugging Face Hub.

What this does
--------------
1. Load a training checkpoint (``runs/<name>/best.pt`` or legacy ``.pt``)
2. Export only ``model_state_dict`` (no optimizer) to ``hf_export/model.safetensors``
3. Write ``hf_export/config.json`` with architecture hyperparameters
4. If the checkpoint uses compact vocab, copy ``vocab_compact.json`` into the export
5. Create the Hub model repo if needed, then upload ``hf_export/``

What this does NOT upload
-------------------------
- ``data/stories.h5`` / ``data/stories_compact.h5`` (datasets)
- optimizer state / full training checkpoint

Prerequisites
-------------
- Trained checkpoint (default: ``runs/baseline/best.pt``)
- Logged in to Hugging Face::

    hf auth login

  or set ``HF_TOKEN``

Usage
-----
::

    python upload_to_hf.py
    python upload_to_hf.py --checkpoint runs/more-context-256-long/best.pt
    python upload_to_hf.py --checkpoint checkpoints/best_model.pt
    python upload_to_hf.py --repo-id wuttichai3/tiny-story
    python upload_to_hf.py --dry-run

Hub page: https://huggingface.co/wuttichai3/tiny-story
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from huggingface_hub import HfApi, create_repo
from safetensors.torch import load_file, save_file

from tiny_story.checkpoint import model_config_from_checkpoint

DEFAULT_REPO_ID = "wuttichai3/tiny-story"
DEFAULT_CHECKPOINT = Path("runs/baseline/best.pt")
LEGACY_CHECKPOINT = Path("checkpoints/best_model.pt")
DEFAULT_EXPORT_DIR = Path("hf_export")
MODEL_WEIGHTS_NAME = "model.safetensors"
VOCAB_MAP_NAME = "vocab_compact.json"


def resolve_checkpoint(path: Path) -> Path:
    if path.exists():
        return path
    if path == DEFAULT_CHECKPOINT and LEGACY_CHECKPOINT.exists():
        print(f"{path} missing; falling back to {LEGACY_CHECKPOINT}")
        return LEGACY_CHECKPOINT
    raise FileNotFoundError(
        f"Missing checkpoint: {path}. Train with "
        "`python -m tiny_story.train --config configs/baseline.yaml` first."
    )


def hub_config_from_checkpoint(ckpt: dict) -> dict:
    """Flat architecture config for Hub ``config.json``."""
    model_cfg = model_config_from_checkpoint(ckpt)
    payload = {
        "vocab_size": model_cfg["vocab_size"],
        "context_length": model_cfg["context_length"],
        "emb_dim": model_cfg["emb_dim"],
        "n_heads": model_cfg["n_heads"],
        "n_blocks": model_cfg["n_blocks"],
        "dropout": model_cfg.get("dropout", 0.1),
        "mlp_type": model_cfg.get("mlp_type", "swiglu"),
        "tokenizer": "gpt2",
        "architecture": "Transformer",
    }
    nested = ckpt.get("config") or {}
    if isinstance(nested, dict):
        data = nested.get("data") or {}
        if data.get("encoding"):
            payload["tokenizer"] = data["encoding"]
        if data.get("vocab_map"):
            payload["vocab_map"] = VOCAB_MAP_NAME
        run_name = nested.get("run_name")
        if run_name:
            payload["run_name"] = run_name
    return payload


def copy_vocab_map(ckpt: dict, export_dir: Path) -> Path | None:
    """Copy compact vocab map into export dir when the checkpoint uses one."""
    nested = ckpt.get("config") or {}
    if not isinstance(nested, dict):
        return None
    data = nested.get("data") or {}
    src = data.get("vocab_map")
    if not src:
        return None
    src_path = Path(src)
    if not src_path.is_absolute():
        # Resolve relative to project root (cwd when running upload_to_hf.py).
        src_path = Path.cwd() / src_path
    if not src_path.exists():
        raise FileNotFoundError(
            f"Checkpoint references vocab_map={src!r} but file is missing: {src_path}"
        )
    dest = export_dir / VOCAB_MAP_NAME
    shutil.copy2(src_path, dest)
    return dest


def state_dict_for_safetensors(state_dict: dict) -> dict[str, torch.Tensor]:
    """Clone contiguous CPU tensors so tied weights do not share storage."""
    return {
        key: value.detach().cpu().contiguous().clone()
        for key, value in state_dict.items()
    }


def export_model_only(
    checkpoint_path: Path,
    export_dir: Path,
    config: dict | None = None,
) -> Path:
    """Write model weights + config into ``export_dir``. Returns that directory."""
    checkpoint_path = resolve_checkpoint(checkpoint_path)
    export_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    model_path = export_dir / MODEL_WEIGHTS_NAME
    tensors = state_dict_for_safetensors(ckpt["model_state_dict"])
    save_file(tensors, str(model_path))

    legacy_pt = export_dir / "model.pt"
    if legacy_pt.exists():
        legacy_pt.unlink()

    hub_cfg = config if config is not None else hub_config_from_checkpoint(ckpt)
    vocab_path = copy_vocab_map(ckpt, export_dir)
    # Drop stale vocab file when exporting a full-vocab checkpoint.
    if vocab_path is None:
        stale = export_dir / VOCAB_MAP_NAME
        if stale.exists():
            stale.unlink()

    payload = {
        **hub_cfg,
        "step": ckpt.get("step"),
        "best_val_loss": (
            float(ckpt["best_val_loss"])
            if ckpt.get("best_val_loss") is not None
            else None
        ),
    }
    config_path = export_dir / "config.json"
    config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Exported {model_path} and {config_path}")
    if vocab_path is not None:
        print(f"Copied vocab map -> {vocab_path}")
    print(f"Config: {payload}")
    return export_dir


def verify_export(checkpoint_path: Path, export_dir: Path) -> None:
    """Round-trip check: safetensors tensors match the checkpoint state_dict."""
    checkpoint_path = resolve_checkpoint(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    expected = ckpt["model_state_dict"]
    loaded = load_file(str(export_dir / MODEL_WEIGHTS_NAME))

    expected_keys = set(expected)
    loaded_keys = set(loaded)
    if expected_keys != loaded_keys:
        missing = sorted(expected_keys - loaded_keys)
        extra = sorted(loaded_keys - expected_keys)
        raise AssertionError(f"Key mismatch. missing={missing} extra={extra}")

    for key in expected_keys:
        if not torch.equal(expected[key].cpu(), loaded[key].cpu()):
            raise AssertionError(f"Tensor mismatch for key: {key}")

    print(
        f"Verified {len(loaded_keys)} tensors in "
        f"{export_dir / MODEL_WEIGHTS_NAME}"
    )


def upload_export(export_dir: Path, repo_id: str, dry_run: bool = False) -> str:
    """Create the Hub repo (if needed) and upload the export folder."""
    url = f"https://huggingface.co/{repo_id}"
    if dry_run:
        files = sorted(p.name for p in export_dir.iterdir() if p.is_file())
        print(f"[dry-run] would upload {files} -> {url}")
        return url

    run_name = None
    config_path = export_dir / "config.json"
    if config_path.exists():
        try:
            run_name = json.loads(config_path.read_text(encoding="utf-8")).get(
                "run_name"
            )
        except json.JSONDecodeError:
            run_name = None
    commit_message = (
        f"Upload {run_name} model-only safetensors"
        if run_name
        else "Upload model-only safetensors weights"
    )
    if (export_dir / VOCAB_MAP_NAME).exists():
        commit_message += " + vocab map"

    create_repo(repo_id, repo_type="model", exist_ok=True)
    api = HfApi()
    commit = api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        delete_patterns=["*.pt"],
    )
    print(f"Uploaded to {commit}")
    return url


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export and upload model-only weights to Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id",
        default=os.environ.get("HF_REPO_ID", DEFAULT_REPO_ID),
        help=f"Hub model id (default: {DEFAULT_REPO_ID})",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help=f"Training checkpoint path (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=DEFAULT_EXPORT_DIR,
        help=f"Local export folder (default: {DEFAULT_EXPORT_DIR})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Export and verify locally but skip Hub upload",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip safetensors round-trip verification",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_dir = export_model_only(
        checkpoint_path=args.checkpoint,
        export_dir=args.export_dir,
    )
    if not args.skip_verify:
        verify_export(args.checkpoint, export_dir)
    url = upload_export(export_dir, args.repo_id, dry_run=args.dry_run)
    print(f"Done: {url}")


if __name__ == "__main__":
    main()
