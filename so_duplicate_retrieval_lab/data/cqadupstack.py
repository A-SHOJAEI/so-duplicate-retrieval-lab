"""Load and preprocess CQADupStack data from HuggingFace for retrieval evaluation.

CQADupStack (Hoogeveen et al., 2015) is a benchmark dataset for community
question-answer duplicate detection, derived from 12 Stack Exchange forums.
We use the MTEB-hosted version: ``mteb/cqadupstack-retrieval``.

Each domain provides:
- A corpus of questions (title + optional body)
- A set of queries
- Relevance judgments mapping each query to its duplicate documents

We split queries 70/15/15 into train/val/test for model development while
keeping the corpus shared (retrieval is always against the full corpus).
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from so_duplicate_retrieval_lab.utils.io import ensure_dir, write_jsonl
from so_duplicate_retrieval_lab.utils.text import normalize_text

LOGGER = logging.getLogger(__name__)


def _load_from_hf(hf_dataset: str, domain: str) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, List[str]]]:
    """Download CQADupStack domain from HuggingFace and return (corpus, queries, qrels)."""
    from datasets import load_dataset

    LOGGER.info("Loading %s / %s from HuggingFace...", hf_dataset, domain)
    ds = load_dataset(hf_dataset, streaming=True)
    row = next(iter(ds[domain]))

    corpus_ids = row["corpus"]["ids"]
    corpus_sents = row["corpus"]["sentences"]
    query_ids = row["queries"]["ids"]
    query_sents = row["queries"]["sentences"]
    rel_qids = row["relevant_docs"]["ids"]
    rel_docs = row["relevant_docs"]["relevant_docs"]

    corpus = dict(zip(corpus_ids, corpus_sents))
    queries = dict(zip(query_ids, query_sents))
    qrels: Dict[str, List[str]] = {}
    for qid, docs in zip(rel_qids, rel_docs):
        qrels[qid] = docs

    LOGGER.info(
        "Loaded domain=%s: corpus=%d, queries=%d, relevance_pairs=%d",
        domain,
        len(corpus),
        len(queries),
        sum(len(v) for v in qrels.values()),
    )
    return corpus, queries, qrels


def build_cqadupstack_splits(
    hf_dataset: str,
    domain: str,
    processed_dir: Path,
    seed: int = 42,
    max_corpus: Optional[int] = None,
    max_queries: Optional[int] = None,
) -> Dict[str, Any]:
    """Load CQADupStack data and write train/val/test splits as JSONL.

    Returns a summary dict with statistics.
    """
    corpus, queries, qrels = _load_from_hf(hf_dataset, domain)

    # Only keep queries that have at least one relevant document in the corpus
    valid_query_ids = [
        qid for qid, docs in qrels.items()
        if qid in queries and any(d in corpus for d in docs)
    ]
    LOGGER.info("Queries with valid relevance judgments: %d / %d", len(valid_query_ids), len(queries))

    # Deterministic shuffle and split 70/15/15
    rng = random.Random(seed)
    rng.shuffle(valid_query_ids)

    if max_queries and max_queries < len(valid_query_ids):
        valid_query_ids = valid_query_ids[:max_queries]

    n = len(valid_query_ids)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    split_ids = {
        "train": valid_query_ids[:n_train],
        "val": valid_query_ids[n_train : n_train + n_val],
        "test": valid_query_ids[n_train + n_val :],
    }

    LOGGER.info(
        "Split sizes: train=%d, val=%d, test=%d",
        len(split_ids["train"]),
        len(split_ids["val"]),
        len(split_ids["test"]),
    )

    # Optionally limit corpus size (for faster experimentation)
    if max_corpus and max_corpus < len(corpus):
        # Keep all docs referenced by qrels, plus random sample to fill
        required_doc_ids: Set[str] = set()
        for qid in valid_query_ids:
            for doc_id in qrels.get(qid, []):
                if doc_id in corpus:
                    required_doc_ids.add(doc_id)

        remaining = [did for did in corpus if did not in required_doc_ids]
        rng.shuffle(remaining)
        keep_ids = required_doc_ids | set(remaining[: max(0, max_corpus - len(required_doc_ids))])
        corpus = {k: v for k, v in corpus.items() if k in keep_ids}
        LOGGER.info("Corpus trimmed to %d documents", len(corpus))

    # Write corpus (shared across all splits)
    processed_dir = ensure_dir(processed_dir)
    corpus_rows = []
    for doc_id in sorted(corpus.keys()):
        text = normalize_text(corpus[doc_id])
        if text:
            corpus_rows.append({"id": doc_id, "text": text})

    write_jsonl(processed_dir / "corpus.jsonl", corpus_rows)
    LOGGER.info("Wrote %d corpus documents to %s", len(corpus_rows), processed_dir / "corpus.jsonl")

    # Build a fast lookup of which doc IDs are in our corpus
    corpus_id_set = {row["id"] for row in corpus_rows}

    # Write query files per split
    stats: Dict[str, Any] = {
        "domain": domain,
        "corpus_size": len(corpus_rows),
        "splits": {},
    }
    for split_name, qid_list in split_ids.items():
        query_rows = []
        for qid in qid_list:
            text = normalize_text(queries[qid])
            positive_ids = [d for d in qrels.get(qid, []) if d in corpus_id_set]
            if text and positive_ids:
                query_rows.append({
                    "query_id": qid,
                    "text": text,
                    "positive_ids": positive_ids,
                })
        write_jsonl(processed_dir / f"queries_{split_name}.jsonl", query_rows)
        stats["splits"][split_name] = {"num_queries": len(query_rows)}
        LOGGER.info("Wrote %d queries for split=%s", len(query_rows), split_name)

    # Write metadata
    meta = {
        "hf_dataset": hf_dataset,
        "domain": domain,
        "seed": seed,
        **stats,
    }
    with (processed_dir / "data_meta.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return stats
