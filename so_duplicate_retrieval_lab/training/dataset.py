"""Build training triplets: (query, positive, hard-negative) with graph candidates."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List

from rank_bm25 import BM25Okapi

from so_duplicate_retrieval_lab.utils.text import tokenize


@dataclass
class TripletExample:
    query_id: str
    pos_id: str
    neg_id: str
    graph_id: str


def _build_bm25_hard_negatives(
    corpus: Dict[str, str], queries: List[Dict]
) -> Dict[str, str]:
    """For each query, find the highest-scoring BM25 non-duplicate as hard negative."""
    doc_ids = sorted(corpus.keys())
    tokenized = [tokenize(corpus[doc_id]) for doc_id in doc_ids]
    bm25 = BM25Okapi(tokenized)

    hard_negatives: Dict[str, str] = {}
    for query in queries:
        qid = query["query_id"]
        positives = set(query["positive_ids"])
        positives.add(qid)
        scores = bm25.get_scores(tokenize(query["text"]))
        ranked = sorted(zip(doc_ids, scores), key=lambda x: x[1], reverse=True)
        negative = None
        for doc_id, _ in ranked:
            if doc_id not in positives:
                negative = doc_id
                break
        if negative is None:
            for doc_id in doc_ids:
                if doc_id not in positives:
                    negative = doc_id
                    break
        if negative is not None:
            hard_negatives[qid] = negative
    return hard_negatives


def _build_random_negatives(
    corpus: Dict[str, str], queries: List[Dict], seed: int
) -> Dict[str, str]:
    rng = random.Random(seed)
    doc_ids = sorted(corpus.keys())
    negatives: Dict[str, str] = {}
    for query in queries:
        qid = query["query_id"]
        excluded = set(query["positive_ids"]) | {qid}
        candidates = [doc_id for doc_id in doc_ids if doc_id not in excluded]
        if candidates:
            negatives[qid] = rng.choice(candidates)
    return negatives


def build_training_examples(
    corpus: Dict[str, str],
    queries: List[Dict],
    negative_mode: str,
    seed: int,
) -> List[TripletExample]:
    if negative_mode == "hard_bm25":
        neg_map = _build_bm25_hard_negatives(corpus, queries)
    elif negative_mode == "random":
        neg_map = _build_random_negatives(corpus, queries, seed=seed)
    else:
        raise ValueError(f"Unsupported negative_mode: {negative_mode}")

    rng = random.Random(seed)
    examples: List[TripletExample] = []
    for query in queries:
        qid = query["query_id"]
        positives = list(query["positive_ids"])
        if not positives or qid not in neg_map:
            continue

        for pos_id in positives:
            graph_candidates = [pid for pid in positives if pid != pos_id]
            graph_id = rng.choice(graph_candidates) if graph_candidates else pos_id
            examples.append(
                TripletExample(
                    query_id=qid,
                    pos_id=pos_id,
                    neg_id=neg_map[qid],
                    graph_id=graph_id,
                )
            )
    return examples
