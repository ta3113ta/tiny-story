"""Decoder-only Transformer for TinyStories language modeling."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import record_function


class MLP(nn.Module):
    """GELU feed-forward (4x expansion)."""

    def __init__(self, n_embed: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_embed, 4 * n_embed)
        self.fc2 = nn.Linear(4 * n_embed, n_embed)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.gelu(self.fc1(x)))


class MLPSwiGLU(nn.Module):
    """SwiGLU feed-forward (~8/3 expansion)."""

    def __init__(self, n_embed: int) -> None:
        super().__init__()
        hidden_dim = int(8 * n_embed / 3)
        self.fc1_data = nn.Linear(n_embed, hidden_dim)
        self.fc1_gate = nn.Linear(n_embed, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        data = self.fc1_data(x)
        gate = F.silu(self.fc1_gate(x))
        return self.fc2(data * gate)


def build_mlp(n_embed: int, mlp_type: str = "swiglu") -> nn.Module:
    mlp_type = mlp_type.lower()
    if mlp_type == "swiglu":
        return MLPSwiGLU(n_embed)
    if mlp_type == "gelu":
        return MLP(n_embed)
    raise ValueError(f"Unknown mlp_type={mlp_type!r}; use 'swiglu' or 'gelu'")


class SingleHeadAttention(nn.Module):
    """Scaled dot-product attention with causal masking."""

    def __init__(self, n_embed: int, head_size: int, context_length: int) -> None:
        super().__init__()
        self.scale = head_size**-0.5
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(context_length, context_length)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, t, _ = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.masked_fill(self.mask[:t, :t] == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        return attn @ v


class MultiHeadAttention(nn.Module):
    """Concatenated parallel attention heads."""

    def __init__(self, n_head: int, n_embed: int, context_length: int) -> None:
        super().__init__()
        assert n_embed % n_head == 0
        head_size = n_embed // n_head
        self.heads = nn.ModuleList(
            [
                SingleHeadAttention(n_embed, head_size, context_length)
                for _ in range(n_head)
            ]
        )
        self.proj = nn.Linear(n_embed, n_embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(out)


class Block(nn.Module):
    """Transformer block: attention + MLP with residual connections."""

    def __init__(
        self,
        n_head: int,
        n_embed: int,
        context_length: int,
        mlp_type: str = "swiglu",
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embed)
        self.attn = MultiHeadAttention(n_head, n_embed, context_length)
        self.ln2 = nn.LayerNorm(n_embed)
        self.mlp = build_mlp(n_embed, mlp_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with record_function("attn"):
            x = x + self.attn(self.ln1(x))
        with record_function("mlp"):
            x = x + self.mlp(self.ln2(x))
        return x


class Transformer(nn.Module):
    """Full decoder-only Transformer for language modeling."""

    def __init__(
        self,
        n_head: int,
        n_embed: int,
        context_length: int,
        vocab_size: int,
        n_blocks: int,
        dropout: float = 0.1,
        mlp_type: str = "swiglu",
    ) -> None:
        super().__init__()
        self.context_length = context_length
        self.n_head = n_head
        self.n_embed = n_embed
        self.vocab_size = vocab_size
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.mlp_type = mlp_type

        self.token_embed = nn.Embedding(vocab_size, n_embed)
        self.position_embed = nn.Embedding(context_length, n_embed)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                Block(n_head, n_embed, context_length, mlp_type=mlp_type)
                for _ in range(n_blocks)
            ]
        )
        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size, bias=False)
        self.register_buffer("pos_idxs", torch.arange(context_length))
        # Weight tying
        self.lm_head.weight = self.token_embed.weight

    @classmethod
    def from_config(cls, model_cfg: dict) -> Transformer:
        return cls(
            n_head=model_cfg["n_heads"],
            n_embed=model_cfg["emb_dim"],
            context_length=model_cfg["context_length"],
            vocab_size=model_cfg["vocab_size"],
            n_blocks=model_cfg["n_blocks"],
            dropout=model_cfg.get("dropout", 0.1),
            mlp_type=model_cfg.get("mlp_type", "swiglu"),
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_hidden: bool = False,
    ):
        """
        Returns
        -------
        logits, loss
            Default training / inference path.
        logits, loss, hiddens
            When ``return_hidden=True``. ``hiddens`` is a list of tensors:
            embedding output, then each block output, then final LayerNorm
            (length = n_blocks + 2).
        """
        b, t = idx.shape
        tok = self.token_embed(idx)
        pos = self.position_embed(self.pos_idxs[:t])
        x = self.drop(tok + pos)

        hiddens: list[torch.Tensor] = []
        if return_hidden:
            hiddens.append(x)

        for block in self.blocks:
            x = block(x)
            if return_hidden:
                hiddens.append(x)

        x = self.ln_f(x)
        if return_hidden:
            hiddens.append(x)

        with record_function("lm_head_ce"):
            logits = self.lm_head(x)
            loss = None
            if targets is not None:
                loss = F.cross_entropy(
                    logits.view(b * t, -1), targets.view(b * t)
                )

        if return_hidden:
            return logits, loss, hiddens
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.context_length :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
