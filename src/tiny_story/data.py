"""HDF5 TinyStories tokenization and batching."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

DEFAULT_H5_PATH = Path("data/stories.h5")
DEFAULT_COMPACT_H5_PATH = Path("data/stories_compact.h5")
DEFAULT_VOCAB_MAP_PATH = Path("data/vocab_compact.json")
DEFAULT_ENCODING = "gpt2"
CHUNK_TOKENS = 1_000_000
GPT2_VOCAB_SIZE = 50257  # token ids 0..50256
PAD_MULTIPLE = 64


def get_batch_iterator(
    path: str | Path,
    batch_size: int,
    context_length: int,
    device: torch.device | str,
    split: str = "train",
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield random ``(xb, yb)`` windows forever from an HDF5 token stream."""
    path = Path(path)
    with h5py.File(path, "r") as h5:
        data = np.asarray(h5[split])
    n = data.shape[0]
    window = np.arange(context_length)
    if rng is None:
        rng = np.random.default_rng()

    while True:
        starts = rng.integers(0, n - context_length, size=batch_size)
        index = starts[:, None] + window
        xb = torch.tensor(data[index], dtype=torch.long, device=device)
        yb = torch.tensor(data[index + 1], dtype=torch.long, device=device)
        yield xb, yb


def print_counts(h5: h5py.File) -> None:
    for name in ("train", "val"):
        print(f"{name}: {h5[name].shape[0]:,} tokens")


def _token_chunks(encoding_name: str, split: str):
    enc = tiktoken.get_encoding(encoding_name)
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    buf: list[int] = []
    for row in tqdm(ds, desc=split):
        buf.extend(enc.encode_ordinary(row["text"]))
        buf.append(enc.eot_token)
        if len(buf) >= CHUNK_TOKENS:
            yield np.asarray(buf, dtype=np.uint16)
            buf.clear()
    if buf:
        yield np.asarray(buf, dtype=np.uint16)


def _write_split(h5: h5py.File, name: str, encoding_name: str, split: str) -> int:
    dset = h5.create_dataset(
        name,
        shape=(0,),
        maxshape=(None,),
        dtype="uint16",
        chunks=(CHUNK_TOKENS,),
    )
    offset = 0
    for chunk in _token_chunks(encoding_name, split):
        n = int(chunk.shape[0])
        dset.resize((offset + n,))
        dset[offset : offset + n] = chunk
        offset += n
    return offset


def ensure_h5(
    path: str | Path = DEFAULT_H5_PATH,
    encoding_name: str = DEFAULT_ENCODING,
    force: bool = False,
) -> Path:
    """Build ``data/stories.h5`` if missing (or when ``force=True``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not force:
        print(f"Already exists: {path}")
        with h5py.File(path, "r") as h5:
            print_counts(h5)
        return path

    enc = tiktoken.get_encoding(encoding_name)
    with h5py.File(path, "w") as h5:
        h5.attrs["encoding"] = encoding_name
        h5.attrs["eot_token"] = enc.eot_token
        for name, split in (("train", "train"), ("val", "validation")):
            n = _write_split(h5, name, encoding_name, split)
            print(f"{name}: {n:,} tokens")
    return path


def pad_vocab_size(n_tokens: int, multiple: int = PAD_MULTIPLE) -> int:
    """Round up so embedding rows align to ``multiple`` (GPU-friendly)."""
    return int(np.ceil(n_tokens / multiple) * multiple)


def build_compact_vocab(
    train_ids: np.ndarray,
    *,
    encoding_name: str = DEFAULT_ENCODING,
    pad_multiple: int = PAD_MULTIPLE,
) -> dict[str, Any]:
    """Closed vocab from train-unique GPT-2 ids + one UNK, padded to ``pad_multiple``.

    ``itos[compact_id]`` is the original GPT-2 id for used rows; ``unk_id`` is the
    reserved compact index for any GPT-2 id never seen in train.
    """
    used = np.unique(train_ids.astype(np.int64))
    itos = used.astype(int).tolist()
    unk_id = len(itos)
    n_live = unk_id + 1  # used rows + UNK
    vocab_size = pad_vocab_size(n_live, pad_multiple)
    return {
        "encoding": encoding_name,
        "pad_multiple": pad_multiple,
        "n_train_unique": int(used.shape[0]),
        "n_live": n_live,
        "vocab_size": vocab_size,
        "unk_id": unk_id,
        "itos": itos,
    }


def load_vocab_map(path: str | Path) -> dict[str, Any]:
    """Load ``vocab_compact.json`` and attach a fast ``stoi`` dict."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    itos: list[int] = payload["itos"]
    unk_id = int(payload["unk_id"])
    stoi = {gpt2_id: compact_id for compact_id, gpt2_id in enumerate(itos)}
    payload["stoi"] = stoi
    payload["unk_id"] = unk_id
    return payload


def save_vocab_map(path: str | Path, vocab: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Do not persist the runtime-only stoi dict.
    serializable = {
        "encoding": vocab["encoding"],
        "pad_multiple": vocab["pad_multiple"],
        "n_train_unique": vocab["n_train_unique"],
        "n_live": vocab["n_live"],
        "vocab_size": vocab["vocab_size"],
        "unk_id": vocab["unk_id"],
        "itos": vocab["itos"],
    }
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return path


def gpt2_to_compact_table(vocab: dict[str, Any]) -> np.ndarray:
    """Lookup table: GPT-2 id -> compact id (OOV -> ``unk_id``)."""
    unk_id = int(vocab["unk_id"])
    table = np.full(GPT2_VOCAB_SIZE, unk_id, dtype=np.int64)
    for compact_id, gpt2_id in enumerate(vocab["itos"]):
        table[int(gpt2_id)] = compact_id
    return table


def remap_ids_to_compact(ids: np.ndarray, table: np.ndarray) -> np.ndarray:
    flat = ids.astype(np.int64).ravel()
    if flat.size and (flat.min() < 0 or flat.max() >= table.shape[0]):
        raise ValueError(
            f"Token id out of GPT-2 range: min={flat.min()} max={flat.max()}"
        )
    return table[flat].reshape(ids.shape).astype(np.uint16)


def encode_to_compact(
    text: str,
    vocab: dict[str, Any],
    *,
    encoding_name: str | None = None,
) -> list[int]:
    """tiktoken encode then map to compact ids (OOV -> UNK)."""
    name = encoding_name or vocab.get("encoding", DEFAULT_ENCODING)
    enc = tiktoken.get_encoding(name)
    stoi: dict[int, int] = vocab["stoi"]
    unk_id = int(vocab["unk_id"])
    return [stoi.get(t, unk_id) for t in enc.encode_ordinary(text)]


def decode_from_compact(
    compact_ids: list[int],
    vocab: dict[str, Any],
    *,
    encoding_name: str | None = None,
) -> str:
    """Map compact ids back to GPT-2 ids then tiktoken-decode.

    UNK and padding slots (no ``itos`` entry) become empty pieces so decode
    stays robust during generation.
    """
    name = encoding_name or vocab.get("encoding", DEFAULT_ENCODING)
    enc = tiktoken.get_encoding(name)
    itos: list[int] = vocab["itos"]
    gpt2_ids: list[int] = []
    for cid in compact_ids:
        if 0 <= cid < len(itos):
            gpt2_ids.append(itos[cid])
    return enc.decode(gpt2_ids)


def _copy_split_remapped(
    src: h5py.Dataset,
    dst_file: h5py.File,
    name: str,
    table: np.ndarray,
) -> int:
    n = int(src.shape[0])
    dset = dst_file.create_dataset(
        name,
        shape=(n,),
        maxshape=(n,),
        dtype="uint16",
        chunks=(min(CHUNK_TOKENS, n),),
    )
    offset = 0
    while offset < n:
        end = min(offset + CHUNK_TOKENS, n)
        chunk = np.asarray(src[offset:end])
        dset[offset:end] = remap_ids_to_compact(chunk, table)
        offset = end
    return n


def ensure_compact_h5(
    *,
    source_h5: str | Path = DEFAULT_H5_PATH,
    compact_h5: str | Path = DEFAULT_COMPACT_H5_PATH,
    vocab_map: str | Path = DEFAULT_VOCAB_MAP_PATH,
    encoding_name: str = DEFAULT_ENCODING,
    force: bool = False,
) -> tuple[Path, Path]:
    """Build remapped HDF5 + vocab map from train-unique GPT-2 ids.

    Returns ``(compact_h5_path, vocab_map_path)``.
    """
    source_h5 = Path(source_h5)
    compact_h5 = Path(compact_h5)
    vocab_map = Path(vocab_map)

    ensure_h5(source_h5, encoding_name=encoding_name, force=False)

    if compact_h5.exists() and vocab_map.exists() and not force:
        print(f"Already exists: {compact_h5}")
        print(f"Already exists: {vocab_map}")
        with h5py.File(compact_h5, "r") as h5:
            print_counts(h5)
        return compact_h5, vocab_map

    print(f"Building compact vocab from {source_h5} ...")
    with h5py.File(source_h5, "r") as src:
        train = np.asarray(src["train"])
        vocab = build_compact_vocab(train, encoding_name=encoding_name)
        table = gpt2_to_compact_table(vocab)

        compact_h5.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(compact_h5, "w") as dst:
            dst.attrs["encoding"] = encoding_name
            dst.attrs["compact"] = True
            dst.attrs["vocab_size"] = vocab["vocab_size"]
            dst.attrs["unk_id"] = vocab["unk_id"]
            dst.attrs["source_h5"] = str(source_h5)
            for name in ("train", "val"):
                n = _copy_split_remapped(src[name], dst, name, table)
                print(f"{name}: {n:,} tokens (remapped)")

    save_vocab_map(vocab_map, vocab)
    print(
        f"Compact vocab: {vocab['n_train_unique']:,} train-unique + UNK "
        f"-> vocab_size={vocab['vocab_size']} (pad {vocab['pad_multiple']})"
    )
    print(f"Wrote {compact_h5}")
    print(f"Wrote {vocab_map}")
    return compact_h5, vocab_map


def ensure_data_from_config(data_cfg: dict[str, Any]) -> Path:
    """Ensure the H5 path referenced by a train config exists.

    If ``vocab_map`` is set, builds the compact remapped corpus; otherwise the
    full GPT-2 ``stories.h5``.
    """
    encoding = data_cfg.get("encoding", DEFAULT_ENCODING)
    h5_path = Path(data_cfg.get("h5_path", DEFAULT_H5_PATH))
    vocab_map = data_cfg.get("vocab_map")
    if vocab_map:
        source = Path(data_cfg.get("source_h5", DEFAULT_H5_PATH))
        ensure_compact_h5(
            source_h5=source,
            compact_h5=h5_path,
            vocab_map=Path(vocab_map),
            encoding_name=encoding,
        )
        return h5_path
    ensure_h5(h5_path, encoding_name=encoding)
    return h5_path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build TinyStories HDF5 token file.")
    parser.add_argument("--path", type=Path, default=DEFAULT_H5_PATH)
    parser.add_argument("--encoding", default=DEFAULT_ENCODING)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Build remapped stories_compact.h5 + vocab_compact.json from --path",
    )
    parser.add_argument(
        "--compact-path",
        type=Path,
        default=DEFAULT_COMPACT_H5_PATH,
        help="Output path for compact HDF5 (with --compact)",
    )
    parser.add_argument(
        "--vocab-map",
        type=Path,
        default=DEFAULT_VOCAB_MAP_PATH,
        help="Output path for vocab map JSON (with --compact)",
    )
    args = parser.parse_args()
    if args.compact:
        ensure_compact_h5(
            source_h5=args.path,
            compact_h5=args.compact_path,
            vocab_map=args.vocab_map,
            encoding_name=args.encoding,
            force=args.force,
        )
    else:
        ensure_h5(args.path, args.encoding, force=args.force)


if __name__ == "__main__":
    main()
