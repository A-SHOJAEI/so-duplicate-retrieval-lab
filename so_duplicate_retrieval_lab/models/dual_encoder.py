from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from so_duplicate_retrieval_lab.utils.text import tokenize


@dataclass
class Vocabulary:
    stoi: Dict[str, int]

    @property
    def pad_id(self) -> int:
        return self.stoi["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.stoi["<unk>"]

    def encode(self, text: str, max_length: int) -> List[int]:
        tokens = tokenize(text)
        ids = [self.stoi.get(tok, self.unk_id) for tok in tokens[:max_length]]
        if not ids:
            ids = [self.unk_id]
        return ids


def build_vocab(texts: Iterable[str], min_freq: int = 1) -> Vocabulary:
    freq: Dict[str, int] = {}
    for text in texts:
        for tok in tokenize(text):
            freq[tok] = freq.get(tok, 0) + 1

    stoi: Dict[str, int] = {"<pad>": 0, "<unk>": 1}
    for tok in sorted(freq.keys()):
        if freq[tok] >= min_freq:
            stoi[tok] = len(stoi)
    return Vocabulary(stoi=stoi)


class DualEncoder(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, pad_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.proj = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Mean-pool token embeddings over non-padding positions.
        mask = (input_ids != 0).unsqueeze(-1)
        emb = self.embedding(input_ids)
        masked = emb * mask
        denom = mask.sum(dim=1).clamp(min=1)
        pooled = masked.sum(dim=1) / denom
        projected = self.proj(pooled)
        return F.normalize(projected, p=2, dim=-1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.encode(input_ids)


def pad_batch(sequences: Sequence[Sequence[int]], pad_value: int) -> torch.Tensor:
    max_len = max(len(seq) for seq in sequences)
    out = torch.full((len(sequences), max_len), pad_value, dtype=torch.long)
    for i, seq in enumerate(sequences):
        out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return out
