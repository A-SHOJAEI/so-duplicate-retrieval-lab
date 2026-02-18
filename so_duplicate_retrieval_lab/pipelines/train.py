"""Training pipeline for dual-encoder models on CQADupStack data."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from so_duplicate_retrieval_lab.config import load_config, resolve_path
from so_duplicate_retrieval_lab.models.dual_encoder import (
    DualEncoder,
    Vocabulary,
    build_vocab,
    pad_batch,
)
from so_duplicate_retrieval_lab.training.dataset import TripletExample, build_training_examples
from so_duplicate_retrieval_lab.utils.io import ensure_dir, read_jsonl
from so_duplicate_retrieval_lab.utils.repro import seed_worker, set_reproducibility

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)


class TripletDataset(Dataset):
    def __init__(
        self,
        examples: List[TripletExample],
        corpus: Dict[str, str],
        query_texts: Dict[str, str],
        vocab: Vocabulary,
        max_length: int,
    ):
        self.examples = examples
        self.corpus = corpus
        self.query_texts = query_texts
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        ex = self.examples[idx]
        q = self.vocab.encode(self.query_texts[ex.query_id], self.max_length)
        p = self.vocab.encode(self.corpus[ex.pos_id], self.max_length)
        n = self.vocab.encode(self.corpus[ex.neg_id], self.max_length)
        g = self.vocab.encode(self.corpus[ex.graph_id], self.max_length)
        return q, p, n, g


def _load_split(processed_dir: Path, split: str) -> tuple[Dict[str, str], List[Dict]]:
    """Load shared corpus and split-specific queries."""
    corpus_rows = list(read_jsonl(processed_dir / "corpus.jsonl"))
    query_rows = list(read_jsonl(processed_dir / f"queries_{split}.jsonl"))
    corpus = {str(row["id"]): row["text"] for row in corpus_rows}
    for row in query_rows:
        row["query_id"] = str(row["query_id"])
        row["positive_ids"] = [str(x) for x in row["positive_ids"]]
    return corpus, query_rows


def _collate_fn(batch, pad_id: int):
    q, p, n, g = zip(*batch)
    return (
        pad_batch(q, pad_id),
        pad_batch(p, pad_id),
        pad_batch(n, pad_id),
        pad_batch(g, pad_id),
    )


def _train_one_system(
    system_name: str,
    graph_weight: float,
    cfg: Dict,
    corpus: Dict[str, str],
    queries: List[Dict],
    checkpoint_dir: Path,
    seed: int,
    deterministic: bool,
) -> Dict[str, float]:
    training_cfg = cfg["training"]
    set_reproducibility(seed, deterministic)

    query_texts = {row["query_id"]: row["text"] for row in queries}
    texts_for_vocab = list(corpus.values()) + list(query_texts.values())
    vocab = build_vocab(texts_for_vocab, min_freq=2)
    LOGGER.info("Vocabulary size: %d (min_freq=2)", len(vocab.stoi))

    examples = build_training_examples(
        corpus=corpus,
        queries=queries,
        negative_mode=training_cfg.get("negative_mode", "hard_bm25"),
        seed=seed,
    )
    if not examples:
        raise ValueError("No training examples were generated; check data preprocessing.")
    LOGGER.info("Built %d training triplets for %s", len(examples), system_name)

    dataset = TripletDataset(
        examples=examples,
        corpus=corpus,
        query_texts=query_texts,
        vocab=vocab,
        max_length=int(training_cfg["max_length"]),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=int(training_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(training_cfg.get("num_workers", 0)),
        worker_init_fn=seed_worker,
        generator=generator,
        collate_fn=lambda b: _collate_fn(b, vocab.pad_id),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Training on device: %s", device)
    model = DualEncoder(
        vocab_size=len(vocab.stoi),
        embedding_dim=int(training_cfg["embedding_dim"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg.get("weight_decay", 0.0)),
    )
    temperature = float(training_cfg["temperature"])

    epochs = int(training_cfg["epochs"])
    loss_trace: List[float] = []
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for q_ids, p_ids, n_ids, g_ids in tqdm(
            loader, desc=f"{system_name} epoch {epoch+1}/{epochs}"
        ):
            q_ids = q_ids.to(device)
            p_ids = p_ids.to(device)
            n_ids = n_ids.to(device)
            g_ids = g_ids.to(device)

            q_emb = model(q_ids)
            p_emb = model(p_ids)
            n_emb = model(n_ids)
            g_emb = model(g_ids)

            pos_sim = F.cosine_similarity(q_emb, p_emb) / temperature
            neg_sim = F.cosine_similarity(q_emb, n_emb) / temperature
            logits = torch.stack([pos_sim, neg_sim], dim=1)
            targets = torch.zeros(logits.size(0), dtype=torch.long, device=device)
            contrastive_loss = F.cross_entropy(logits, targets)

            graph_loss = (1.0 - F.cosine_similarity(q_emb, g_emb)).mean()
            total_loss = contrastive_loss + graph_weight * graph_loss

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            epoch_loss += float(total_loss.item())

        epoch_loss /= max(len(loader), 1)
        loss_trace.append(epoch_loss)
        LOGGER.info("%s epoch %d loss=%.6f", system_name, epoch + 1, epoch_loss)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"{system_name}.pt"
    torch.save(
        {
            "system_name": system_name,
            "state_dict": model.state_dict(),
            "vocab": vocab.stoi,
            "max_length": int(training_cfg["max_length"]),
            "embedding_dim": int(training_cfg["embedding_dim"]),
            "seed": seed,
            "deterministic": deterministic,
            "graph_weight": graph_weight,
        },
        ckpt_path,
    )

    return {
        "checkpoint": str(ckpt_path),
        "final_loss": loss_trace[-1],
        "loss_trace": loss_trace,
        "num_examples": len(examples),
        "vocab_size": len(vocab.stoi),
    }


def run_training(config_path: str) -> None:
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    deterministic = bool(cfg.get("deterministic", True))

    processed_dir = resolve_path(cfg, cfg["data"]["processed_dir"])
    corpus, queries = _load_split(processed_dir, "train")
    if not corpus or not queries:
        raise ValueError(f"Training split is empty in {processed_dir}")
    LOGGER.info("Training data: %d corpus docs, %d queries", len(corpus), len(queries))

    checkpoint_dir = ensure_dir(resolve_path(cfg, cfg["training"]["output_dir"]))
    metrics = {}

    metrics["dual_encoder_graph"] = _train_one_system(
        system_name="dual_encoder_graph",
        graph_weight=float(cfg["training"].get("graph_weight", 0.2)),
        cfg=cfg,
        corpus=corpus,
        queries=queries,
        checkpoint_dir=checkpoint_dir,
        seed=seed,
        deterministic=deterministic,
    )

    metrics["ablation_contrastive_only"] = _train_one_system(
        system_name="ablation_contrastive_only",
        graph_weight=0.0,
        cfg=cfg,
        corpus=corpus,
        queries=queries,
        checkpoint_dir=checkpoint_dir,
        seed=seed,
        deterministic=deterministic,
    )

    out_dir = ensure_dir(resolve_path(cfg, cfg["artifacts_dir"]))
    with (out_dir / "train_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    LOGGER.info("Training complete. Summary saved to %s", out_dir / "train_summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train dual-encoder models.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()
    run_training(args.config)


if __name__ == "__main__":
    main()
