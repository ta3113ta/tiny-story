"""CLI training loop for TinyStories Transformer experiments."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import wandb
from torch.optim import AdamW

from tiny_story.checkpoint import save_checkpoint, write_run_meta
from tiny_story.config import load_config
from tiny_story.data import ensure_data_from_config, get_batch_iterator, load_vocab_map
from tiny_story.model import Transformer


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(
    it: int,
    *,
    learning_rate: float,
    warmup_iters: int,
    lr_decay_iters: int,
    min_lr: float,
) -> float:
    """Cosine schedule with linear warmup."""
    if it < warmup_iters:
        return learning_rate * (it + 1) / warmup_iters
    if it > lr_decay_iters:
        return min_lr
    ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def gpu_mem_metrics() -> dict[str, float]:
    """Peak / current CUDA memory vs device capacity (for OOM headroom)."""
    if not torch.cuda.is_available():
        return {}
    props = torch.cuda.get_device_properties(0)
    total = float(props.total_memory)
    gib = 1024.0**3
    allocated = float(torch.cuda.memory_allocated())
    reserved = float(torch.cuda.memory_reserved())
    max_allocated = float(torch.cuda.max_memory_allocated())
    max_reserved = float(torch.cuda.max_memory_reserved())
    return {
        "gpu/mem_allocated_gb": allocated / gib,
        "gpu/mem_reserved_gb": reserved / gib,
        "gpu/mem_max_allocated_gb": max_allocated / gib,
        "gpu/mem_max_reserved_gb": max_reserved / gib,
        "gpu/mem_total_gb": total / gib,
        "gpu/mem_fraction": max_allocated / total if total > 0 else 0.0,
    }


@torch.no_grad()
def estimate_loss(
    model: Transformer,
    *,
    h5_path: Path,
    batch_size: int,
    context_length: int,
    device: torch.device,
    split: str,
    eval_iters: int,
    use_amp: bool,
    amp_device_type: str,
) -> float:
    model.eval()
    losses: list[float] = []
    it = get_batch_iterator(h5_path, batch_size, context_length, device, split=split)
    for i, (x, y) in enumerate(it):
        if i >= eval_iters:
            break
        with torch.amp.autocast(amp_device_type, enabled=use_amp):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses)) if losses else float("inf")


def resolve_run_dir(cfg: dict[str, Any], run_name: str | None) -> Path:
    name = run_name or cfg.get("run_name") or "baseline"
    root = Path(cfg.get("checkpoint", {}).get("dir", "runs"))
    return root / name


def train(cfg: dict[str, Any], *, run_name: str | None = None) -> Path:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    model_cfg = cfg["model"]
    data_cfg = cfg.get("data", {})
    train_cfg = cfg["train"]
    wandb_cfg = cfg.get("wandb", {})
    ckpt_cfg = cfg.get("checkpoint", {})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    amp_device_type = "cuda" if device.type == "cuda" else "cpu"

    h5_path = ensure_data_from_config(data_cfg)
    vocab_map_path = data_cfg.get("vocab_map")
    if vocab_map_path:
        vmap = load_vocab_map(vocab_map_path)
        expected = int(vmap["vocab_size"])
        actual = int(model_cfg["vocab_size"])
        if actual != expected:
            raise ValueError(
                f"model.vocab_size={actual} does not match "
                f"{vocab_map_path} vocab_size={expected}"
            )

    run_dir = resolve_run_dir(cfg, run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_meta(run_dir, cfg)
    best_path = run_dir / "best.pt"

    model = Transformer.from_config(model_cfg).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        betas=tuple(train_cfg.get("betas", (0.9, 0.95))),
        weight_decay=float(train_cfg.get("weight_decay", 0.1)),
    )
    scaler = torch.amp.GradScaler(amp_device_type, enabled=use_amp)

    max_iters = int(train_cfg["max_iters"])
    batch_size = int(train_cfg["batch_size"])
    context_length = int(model_cfg["context_length"])
    eval_interval = int(train_cfg.get("eval_interval", 250))
    eval_iters = int(train_cfg.get("eval_iters", 50))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    learning_rate = float(train_cfg["learning_rate"])
    warmup_iters = int(train_cfg.get("warmup_iters", 200))
    lr_decay_iters = int(train_cfg.get("lr_decay_iters", max_iters))
    min_lr = float(train_cfg.get("min_lr", learning_rate / 10))

    start_step = 0
    best_val = float("inf")
    resume = bool(ckpt_cfg.get("resume", True))
    if resume and best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"]) + 1
        best_val = float(ckpt["best_val_loss"])
        print(
            f"Resuming from {best_path} step {ckpt['step']} | "
            f"best val loss: {best_val:.4f}"
        )
    else:
        print(f"Training from scratch -> {run_dir}")

    use_wandb = bool(wandb_cfg.get("enabled", True))
    if use_wandb:
        wandb.init(
            project=wandb_cfg.get("project", "tiny-story"),
            name=run_dir.name,
            config=cfg,
            dir=str(run_dir),
        )

    print(
        f"{'Step':>6} | {'Train Loss':>10} | {'Val Loss':>10} | "
        f"{'Train PPL':>10} | {'Val PPL':>10} | {'LR':>9} | "
        f"{'tok/s':>8} | {'Time':>6}"
    )
    print("-" * 90)

    rng = np.random.default_rng(seed)
    data_iter = get_batch_iterator(
        h5_path, batch_size, context_length, device, "train", rng=rng
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    t_start = time.time()
    clipped_steps = 0
    tokens_per_step = batch_size * context_length
    # Train-only throughput (excludes eval). Reset after each eval print.
    interval_tokens = 0
    interval_t0 = time.perf_counter()
    tokens_per_sec = 0.0

    if start_step >= max_iters:
        print(f"Checkpoint already at/past MAX_ITERS ({max_iters}). Nothing to train.")

    for step in range(start_step, max_iters):
        x, y = next(data_iter)

        lr = get_lr(
            step,
            learning_rate=learning_rate,
            warmup_iters=warmup_iters,
            lr_decay_iters=lr_decay_iters,
            min_lr=min_lr,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        with torch.amp.autocast(amp_device_type, enabled=use_amp):
            _, loss = model(x, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()
        clipped_steps += int(grad_norm > grad_clip)
        clip_fraction = clipped_steps / (step + 1)

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        interval_tokens += tokens_per_step

        log: dict[str, Any] = {
            "train/batch_loss": loss.item(),
            "lr": lr,
            "grad_norm": grad_norm,
            "clip_fraction": clip_fraction,
            **gpu_mem_metrics(),
        }

        if step % eval_interval == 0 or step == max_iters - 1:
            # Flush GPU work so interval time reflects train compute, not launch.
            if device.type == "cuda":
                torch.cuda.synchronize()
            interval_dt = time.perf_counter() - interval_t0
            tokens_per_sec = (
                interval_tokens / interval_dt if interval_dt > 0 else 0.0
            )

            tr = estimate_loss(
                model,
                h5_path=h5_path,
                batch_size=batch_size,
                context_length=context_length,
                device=device,
                split="train",
                eval_iters=eval_iters,
                use_amp=use_amp,
                amp_device_type=amp_device_type,
            )
            vl = estimate_loss(
                model,
                h5_path=h5_path,
                batch_size=batch_size,
                context_length=context_length,
                device=device,
                split="val",
                eval_iters=eval_iters,
                use_amp=use_amp,
                amp_device_type=amp_device_type,
            )
            
            train_ppl = math.exp(tr) if tr < 100 else float("inf")
            val_ppl = math.exp(vl) if vl < 100 else float("inf")
            elapsed = time.time() - t_start

            print(
                f"{step:>6} | {tr:>10.4f} | {vl:>10.4f} | "
                f"{train_ppl:>10.2f} | {val_ppl:>10.2f} | {lr:>9.2e} | "
                f"{tokens_per_sec:>8.0f} | {elapsed:>5.0f}s"
            )

            if vl < best_val:
                best_val = vl
                save_checkpoint(
                    best_path,
                    model=model,
                    optimizer=optimizer,
                    step=step,
                    best_val_loss=best_val,
                    config=cfg,
                    seed=seed,
                )

            log.update(
                {
                    "train/loss": tr,
                    "val/loss": vl,
                    "train/ppl": train_ppl,
                    "val/ppl": val_ppl,
                    "best_val_loss": best_val,
                    "perf/tokens_per_sec": tokens_per_sec,
                }
            )

            # Restart train-only timer after eval so next interval excludes it.
            interval_tokens = 0
            if device.type == "cuda":
                torch.cuda.synchronize()
            interval_t0 = time.perf_counter()

        if use_wandb:
            wandb.log(log, step=step)

    print("-" * 90)
    print(
        f"Training complete. Best val loss: {best_val:.4f} "
        f"(PPL: {math.exp(best_val):.2f})"
    )
    print(f"Checkpoint: {best_path}")

    if use_wandb:
        wandb.finish()
        
    return best_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a TinyStories Transformer from a YAML config."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to experiment YAML (e.g. configs/baseline.yaml)",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Override run_name / output folder under runs/",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.no_wandb:
        cfg.setdefault("wandb", {})
        cfg["wandb"]["enabled"] = False
    train(cfg, run_name=args.run_name)


if __name__ == "__main__":
    main()
