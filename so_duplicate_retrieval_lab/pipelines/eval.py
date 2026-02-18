"""Evaluation pipeline: BM25, SBERT, and trained dual-encoder systems."""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
from rank_bm25 import BM25Okapi

from so_duplicate_retrieval_lab.config import load_config, resolve_path
from so_duplicate_retrieval_lab.eval.metrics import (
    QueryMetricBundle,
    aggregate_metrics,
    compute_query_metrics,
    paired_bootstrap_ci,
)
from so_duplicate_retrieval_lab.models.dual_encoder import DualEncoder, Vocabulary, pad_batch
from so_duplicate_retrieval_lab.utils.io import ensure_dir, read_jsonl
from so_duplicate_retrieval_lab.utils.text import tokenize

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)


def _load_split(processed_dir: Path, split: str) -> tuple[Dict[str, str], List[Dict]]:
    """Load shared corpus and split-specific queries."""
    corpus_rows = list(read_jsonl(processed_dir / "corpus.jsonl"))
    query_rows = list(read_jsonl(processed_dir / f"queries_{split}.jsonl"))
    corpus = {str(row["id"]): row["text"] for row in corpus_rows}
    parsed_queries: List[Dict] = []
    for row in query_rows:
        parsed_queries.append(
            {
                "query_id": str(row["query_id"]),
                "text": row["text"],
                "positive_ids": {str(x) for x in row["positive_ids"]},
            }
        )
    return corpus, parsed_queries


def _eval_bm25(
    corpus: Dict[str, str], queries: List[Dict]
) -> Tuple[Dict, List[QueryMetricBundle], List[float]]:
    LOGGER.info("Evaluating BM25 baseline over %d corpus docs...", len(corpus))
    doc_ids = sorted(corpus.keys())
    bm25 = BM25Okapi([tokenize(corpus[doc_id]) for doc_id in doc_ids])

    bundles: List[QueryMetricBundle] = []
    latencies_ms: List[float] = []
    for q in queries:
        start = time.perf_counter()
        scores = bm25.get_scores(tokenize(q["text"]))
        order = np.argsort(-scores)
        ranked_ids = [doc_ids[i] for i in order if doc_ids[i] != q["query_id"]]
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        bundles.append(compute_query_metrics(ranked_ids, q["positive_ids"]))

    metrics = aggregate_metrics(bundles)
    metrics["p95_latency_ms/query"] = (
        float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    )
    return metrics, bundles, latencies_ms


def _eval_sbert(
    corpus: Dict[str, str],
    queries: List[Dict],
    model_name: str,
    batch_size: int = 128,
) -> Tuple[Dict, List[QueryMetricBundle], List[float]]:
    """Evaluate a pretrained sentence-transformers model (no fine-tuning)."""
    from sentence_transformers import SentenceTransformer

    LOGGER.info("Loading SBERT model: %s", model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)

    doc_ids = sorted(corpus.keys())
    corpus_texts = [corpus[d] for d in doc_ids]

    LOGGER.info("Encoding %d corpus documents with SBERT...", len(doc_ids))
    corpus_emb = model.encode(
        corpus_texts, batch_size=batch_size, show_progress_bar=True, convert_to_tensor=True
    )

    bundles: List[QueryMetricBundle] = []
    latencies_ms: List[float] = []

    for q in queries:
        start = time.perf_counter()
        q_emb = model.encode([q["text"]], convert_to_tensor=True)
        scores = torch.mv(corpus_emb, q_emb.squeeze(0))

        if q["query_id"] in corpus:
            self_idx = doc_ids.index(q["query_id"])
            scores[self_idx] = -1e9

        order = torch.argsort(scores, descending=True)
        ranked_ids = [doc_ids[int(i)] for i in order.tolist()]
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        bundles.append(compute_query_metrics(ranked_ids, q["positive_ids"]))

    metrics = aggregate_metrics(bundles)
    metrics["p95_latency_ms/query"] = (
        float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    )
    LOGGER.info("SBERT evaluation complete: %d queries", len(queries))
    return metrics, bundles, latencies_ms


def _encode_texts(
    model: DualEncoder,
    vocab: Vocabulary,
    texts: Sequence[str],
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    encoded = [vocab.encode(text, max_length) for text in texts]
    outputs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(encoded), batch_size):
            batch_ids = pad_batch(encoded[i : i + batch_size], vocab.pad_id).to(device)
            outputs.append(model(batch_ids).cpu())
    return torch.cat(outputs, dim=0) if outputs else torch.empty((0, 1))


def _load_model(
    checkpoint_path: Path, device: torch.device
) -> tuple[DualEncoder, Vocabulary, int]:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    vocab = Vocabulary(stoi={str(k): int(v) for k, v in payload["vocab"].items()})
    model = DualEncoder(
        vocab_size=len(vocab.stoi),
        embedding_dim=int(payload["embedding_dim"]),
        pad_idx=vocab.pad_id,
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, vocab, int(payload["max_length"])


def _eval_dual_encoder(
    system_name: str,
    checkpoint_path: Path,
    corpus: Dict[str, str],
    queries: List[Dict],
    eval_batch_size: int,
) -> Tuple[Dict, List[QueryMetricBundle], List[float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, max_length = _load_model(checkpoint_path, device)

    doc_ids = sorted(corpus.keys())
    corpus_texts = [corpus[doc_id] for doc_id in doc_ids]
    LOGGER.info("Encoding %d corpus docs for %s...", len(doc_ids), system_name)
    corpus_emb = _encode_texts(
        model, vocab, corpus_texts, max_length, eval_batch_size, device
    ).to(device)

    bundles: List[QueryMetricBundle] = []
    latencies_ms: List[float] = []

    for q in queries:
        start = time.perf_counter()
        q_emb = _encode_texts(model, vocab, [q["text"]], max_length, 1, device).to(device)
        scores = torch.mv(corpus_emb, q_emb.squeeze(0))

        if q["query_id"] in corpus:
            self_idx = doc_ids.index(q["query_id"])
            scores[self_idx] = -1e9

        order = torch.argsort(scores, descending=True)
        ranked_ids = [doc_ids[int(i)] for i in order.tolist()]

        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        bundles.append(compute_query_metrics(ranked_ids, q["positive_ids"]))

    metrics = aggregate_metrics(bundles)
    metrics["p95_latency_ms/query"] = (
        float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    )
    LOGGER.info("Evaluated %s with %d queries", system_name, len(queries))
    return metrics, bundles, latencies_ms


def run_eval(config_path: str) -> None:
    cfg = load_config(config_path)
    eval_cfg = cfg["eval"]
    eval_batch_size = int(eval_cfg.get("eval_batch_size", 128))
    bootstrap_samples = int(eval_cfg.get("bootstrap_samples", 1000))

    processed_dir = resolve_path(cfg, cfg["data"]["processed_dir"])
    artifacts_dir = ensure_dir(resolve_path(cfg, cfg["artifacts_dir"]))
    checkpoint_dir = resolve_path(cfg, cfg["training"]["output_dir"])

    # Evaluate on test split
    corpus, queries = _load_split(processed_dir, "test")
    if not corpus or not queries:
        raise ValueError(f"Test split is empty in {processed_dir}")
    LOGGER.info("Evaluation: %d corpus docs, %d test queries", len(corpus), len(queries))

    systems = eval_cfg.get(
        "systems",
        ["bm25_baseline", "sbert_baseline", "dual_encoder_graph", "ablation_contrastive_only"],
    )

    results = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "config": cfg["_config_path"],
        "split": "test",
        "num_corpus": len(corpus),
        "num_queries": len(queries),
        "systems": {},
    }

    for system_name in systems:
        LOGGER.info("--- Evaluating system: %s ---", system_name)
        if system_name == "bm25_baseline":
            metrics, bundles, _ = _eval_bm25(corpus=corpus, queries=queries)
        elif system_name == "sbert_baseline":
            sbert_model = eval_cfg.get(
                "sbert_model", "sentence-transformers/all-MiniLM-L6-v2"
            )
            metrics, bundles, _ = _eval_sbert(
                corpus=corpus,
                queries=queries,
                model_name=sbert_model,
                batch_size=eval_batch_size,
            )
        else:
            ckpt_path = checkpoint_dir / f"{system_name}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"Missing checkpoint for {system_name}: {ckpt_path}"
                )
            metrics, bundles, _ = _eval_dual_encoder(
                system_name=system_name,
                checkpoint_path=ckpt_path,
                corpus=corpus,
                queries=queries,
                eval_batch_size=eval_batch_size,
            )

        mrr_values = [b.mrr10 for b in bundles]
        recall10_values = [b.recall10 for b in bundles]
        mrr_ci = paired_bootstrap_ci(
            mrr_values, n_samples=bootstrap_samples, seed=int(cfg.get("seed", 42))
        )
        recall10_ci = paired_bootstrap_ci(
            recall10_values,
            n_samples=bootstrap_samples,
            seed=int(cfg.get("seed", 42)) + 1,
        )

        description_map = {
            "bm25_baseline": "BM25 lexical retrieval over normalized question text.",
            "sbert_baseline": f"Pretrained sentence-transformers ({eval_cfg.get('sbert_model', 'all-MiniLM-L6-v2')}), zero-shot.",
            "dual_encoder_graph": "Trained dual-encoder with contrastive loss, BM25 hard negatives, and graph consistency regularizer.",
            "ablation_contrastive_only": "Ablation: same dual-encoder without graph consistency (contrastive only).",
        }

        results["systems"][system_name] = {
            "description": description_map.get(system_name, system_name),
            "metrics": metrics,
            "paired_bootstrap_95ci": {
                "MRR@10": {"low": mrr_ci[0], "high": mrr_ci[1]},
                "Recall@10": {"low": recall10_ci[0], "high": recall10_ci[1]},
            },
        }

    out_path = artifacts_dir / "results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    LOGGER.info("Wrote evaluation results to %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval systems.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()
    run_eval(args.config)


if __name__ == "__main__":
    main()
