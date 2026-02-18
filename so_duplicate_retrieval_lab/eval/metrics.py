"""Retrieval evaluation metrics: MRR, Recall, nDCG, MAP, and bootstrap CIs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np


@dataclass
class QueryMetricBundle:
    mrr10: float
    recall1: float
    recall10: float
    recall50: float
    ndcg10: float
    ap: float
    precision1: float


def _dcg(relevances: Sequence[int]) -> float:
    score = 0.0
    for i, rel in enumerate(relevances, start=1):
        if rel:
            score += 1.0 / np.log2(i + 1)
    return score


def compute_query_metrics(
    ranked_ids: Sequence[str], positives: Set[str]
) -> QueryMetricBundle:
    if not positives:
        return QueryMetricBundle(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    hits = [1 if rid in positives else 0 for rid in ranked_ids]

    # MRR@10
    rr = 0.0
    for idx, hit in enumerate(hits[:10], start=1):
        if hit:
            rr = 1.0 / idx
            break

    # Recall@k
    recall = lambda k: sum(
        1 for rid in ranked_ids[:k] if rid in positives
    ) / float(len(positives))

    # nDCG@10
    top10_rel = [1 if rid in positives else 0 for rid in ranked_ids[:10]]
    idcg = _dcg([1] * min(len(positives), 10))
    ndcg10 = _dcg(top10_rel) / idcg if idcg > 0 else 0.0

    # MAP (over full ranking)
    cumulative_hits = 0
    precision_sum = 0.0
    for idx, rid in enumerate(ranked_ids, start=1):
        if rid in positives:
            cumulative_hits += 1
            precision_sum += cumulative_hits / idx
    ap = precision_sum / len(positives)

    return QueryMetricBundle(
        mrr10=rr,
        recall1=recall(1),
        recall10=recall(10),
        recall50=recall(50),
        ndcg10=ndcg10,
        ap=ap,
        precision1=float(ranked_ids[0] in positives) if ranked_ids else 0.0,
    )


def aggregate_metrics(bundles: Iterable[QueryMetricBundle]) -> Dict[str, float]:
    rows = list(bundles)
    if not rows:
        return {
            "MRR@10": 0.0,
            "Recall@1": 0.0,
            "Recall@10": 0.0,
            "Recall@50": 0.0,
            "nDCG@10": 0.0,
            "MAP": 0.0,
            "Precision@1": 0.0,
        }

    arr = np.array(
        [
            [r.mrr10, r.recall1, r.recall10, r.recall50, r.ndcg10, r.ap, r.precision1]
            for r in rows
        ],
        dtype=np.float64,
    )

    mean = arr.mean(axis=0)
    return {
        "MRR@10": float(mean[0]),
        "Recall@1": float(mean[1]),
        "Recall@10": float(mean[2]),
        "Recall@50": float(mean[3]),
        "nDCG@10": float(mean[4]),
        "MAP": float(mean[5]),
        "Precision@1": float(mean[6]),
    }


def paired_bootstrap_ci(
    values: Sequence[float],
    n_samples: int,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    if not values:
        return (0.0, 0.0)

    rng = np.random.default_rng(seed)
    arr = np.array(values, dtype=np.float64)
    n = len(arr)
    stats = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        idx = rng.integers(0, n, size=n)
        stats[i] = arr[idx].mean()

    low = float(np.quantile(stats, alpha / 2.0))
    high = float(np.quantile(stats, 1.0 - alpha / 2.0))
    return low, high
