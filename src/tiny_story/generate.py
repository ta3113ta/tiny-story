"""Generate text from a run checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import tiktoken
import torch

from tiny_story.checkpoint import build_model_from_checkpoint
from tiny_story.data import decode_from_compact, encode_to_compact, load_vocab_map


def generate_text(
    checkpoint: Path,
    prompt: str,
    *,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 40,
    device: str | None = None,
) -> str:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device_t = torch.device(device)

    model, ckpt = build_model_from_checkpoint(checkpoint, map_location=device_t)
    model.to(device_t)
    model.eval()

    cfg = ckpt.get("config") or {}
    data_cfg = cfg.get("data") or {}
    encoding_name = (
        data_cfg.get("encoding")
        or cfg.get("tokenizer")
        or "gpt2"
    )
    vocab_map_path = data_cfg.get("vocab_map")

    if vocab_map_path:
        vocab = load_vocab_map(vocab_map_path)
        compact_ids = encode_to_compact(
            prompt, vocab, encoding_name=encoding_name
        )
        idx = torch.tensor([compact_ids], dtype=torch.long, device=device_t)
        out = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        return decode_from_compact(
            out[0].tolist(), vocab, encoding_name=encoding_name
        )

    enc = tiktoken.get_encoding(encoding_name)
    idx = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device_t)
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return enc.decode(out[0].tolist())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/baseline/best.pt"),
        help="Path to best.pt (or legacy checkpoints/best_model.pt)",
    )
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = generate_text(
        args.checkpoint,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(text)


if __name__ == "__main__":
    main()
