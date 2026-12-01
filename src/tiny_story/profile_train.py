"""Profile one real training step path (data + AMP + AdamW) with torch.profiler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.profiler import (
    ProfilerActivity,
    profile,
    record_function,
    schedule,
    tensorboard_trace_handler,
)

from tiny_story.config import load_config
from tiny_story.data import ensure_data_from_config, get_batch_iterator, load_vocab_map
from tiny_story.model import Transformer
from tiny_story.train import get_lr, set_seed

# Labels from model.py record_function regions.
REGION_KEYS = ("attn", "mlp", "lm_head_ce")


def _cuda_us(evt: Any) -> float:
    """Self CUDA time in microseconds (0 if CPU-only build / no CUDA stats)."""
    for attr in ("self_device_time_total", "self_cuda_time_total"):
        if hasattr(evt, attr):
            return float(getattr(evt, attr))
    return 0.0


def summarize_regions(prof: profile) -> dict[str, Any]:
    """Aggregate self CUDA time for attn / mlp / lm_head_ce vs train_step."""
    by_key: dict[str, float] = {}
    for evt in prof.key_averages():
        by_key[evt.key] = by_key.get(evt.key, 0.0) + _cuda_us(evt)

    step_us = by_key.get("train_step", 0.0)
    regions = {k: by_key.get(k, 0.0) for k in REGION_KEYS}
    labeled = sum(regions.values())
    other_us = max(step_us - labeled, 0.0) if step_us > 0 else 0.0

    def pct(us: float) -> float | None:
        if step_us <= 0:
            return None
        return 100.0 * us / step_us

    return {
        "train_step_self_cuda_us": step_us,
        "regions_self_cuda_us": {**regions, "other_in_step": other_us},
        "regions_pct_of_train_step": {
            **{k: pct(v) for k, v in regions.items()},
            "other_in_step": pct(other_us),
        },
        "note": (
            "Percents are self CUDA time of record_function labels "
            "relative to train_step (fwd+bwd+opt). Labels wrap forward "
            "regions in model.py; most autograd, optimizer, and dtype "
            "copies land in other_in_step. Approximate shares only."
        ),
    }


def run_profile(
    cfg: dict[str, Any],
    *,
    warmup_steps: int = 10,
    active_steps: int = 20,
    wait: int = 1,
    schedule_warmup: int = 1,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    model_cfg = cfg["model"]
    data_cfg = cfg.get("data", {})
    train_cfg = cfg["train"]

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

    model = Transformer.from_config(model_cfg).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        betas=tuple(train_cfg.get("betas", (0.9, 0.95))),
        weight_decay=float(train_cfg.get("weight_decay", 0.1)),
    )
    scaler = torch.amp.GradScaler(amp_device_type, enabled=use_amp)

    batch_size = int(train_cfg["batch_size"])
    context_length = int(model_cfg["context_length"])
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    learning_rate = float(train_cfg["learning_rate"])
    warmup_iters = int(train_cfg.get("warmup_iters", 200))
    max_iters = int(train_cfg["max_iters"])
    lr_decay_iters = int(train_cfg.get("lr_decay_iters", max_iters))
    min_lr = float(train_cfg.get("min_lr", learning_rate / 10))

    rng = np.random.default_rng(seed)
    data_iter = get_batch_iterator(
        h5_path, batch_size, context_length, device, "train", rng=rng
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)

    def one_step(step: int) -> None:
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
        with record_function("train_step"):
            with torch.amp.autocast(amp_device_type, enabled=use_amp):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

    print(
        f"Device={device} AMP={use_amp} B={batch_size} T={context_length} "
        f"V={model_cfg['vocab_size']} | pre-warmup={warmup_steps} "
        f"profiler wait={wait} warmup={schedule_warmup} active={active_steps}"
    )

    for step in range(warmup_steps):
        one_step(step)
    if device.type == "cuda":
        torch.cuda.synchronize()

    out = out_dir or Path("runs/profiler")
    out.mkdir(parents=True, exist_ok=True)

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    total_prof_steps = wait + schedule_warmup + active_steps
    with profile(
        activities=activities,
        schedule=schedule(
            wait=wait, warmup=schedule_warmup, active=active_steps, repeat=1
        ),
        on_trace_ready=tensorboard_trace_handler(str(out)),
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        for i in range(total_prof_steps):
            one_step(warmup_steps + i)
            if device.type == "cuda":
                torch.cuda.synchronize()
            prof.step()

    sort_key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
    table = prof.key_averages().table(sort_by=sort_key, row_limit=30)
    print(table)

    summary = summarize_regions(prof)
    summary["config"] = {
        "batch_size": batch_size,
        "context_length": context_length,
        "vocab_size": int(model_cfg["vocab_size"]),
        "emb_dim": int(model_cfg["emb_dim"]),
        "n_heads": int(model_cfg["n_heads"]),
        "n_blocks": int(model_cfg["n_blocks"]),
        "mlp_type": model_cfg.get("mlp_type", "swiglu"),
        "device": str(device),
        "use_amp": use_amp,
        "warmup_steps": warmup_steps,
        "active_steps": active_steps,
    }
    summary["trace_dir"] = str(out.resolve())

    summary_path = out / "profile_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSummary -> {summary_path.resolve()}")
    print(json.dumps(summary["regions_pct_of_train_step"], indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Profile the real TinyStories train step (HDF5 batch + AMP + AdamW)."
        )
    )
    p.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML config (e.g. configs/more-context-256-long.yaml)",
    )
    p.add_argument(
        "--warmup-steps",
        type=int,
        default=10,
        help="Steps before profiler starts (default 10)",
    )
    p.add_argument(
        "--active-steps",
        type=int,
        default=20,
        help="Profiler active steps (default 20)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/profiler"),
        help="TensorBoard traces + profile_summary.json",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    run_profile(
        cfg,
        warmup_steps=args.warmup_steps,
        active_steps=args.active_steps,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
