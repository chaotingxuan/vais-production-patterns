"""Core IR evaluation metrics (NDCG@K, MRR@K) and multi-system pooling debiaser."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence


def _dedupe_preserve_order(doc_ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for doc_id in doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out


def dcg_at_k(relevances: Sequence[float], k: int = 10) -> float:
    """Compute Discounted Cumulative Gain using exponential gains (2^rel - 1)."""
    if k <= 0:
        raise ValueError("k must be positive.")
    total = 0.0
    for rank_idx, rel in enumerate(relevances[:k], start=1):
        gain = (2.0**rel) - 1.0
        total += gain / math.log2(rank_idx + 1.0)
    return total


def ndcg_at_k(
    ranked_doc_ids: Sequence[str],
    judgments: Mapping[str, float],
    *,
    k: int = 10,
    ideal_pool_doc_ids: Iterable[str] | None = None,
) -> float:
    """Compute NDCG@K against a pooled judgment set (bounded strictly to [0.0, 1.0]).

    Deduplicates `ranked_doc_ids` (keeping first occurrence) and unions `ideal_pool_doc_ids`
    with the evaluated top-k docs so duplicate IDs or omitted pool members can never push
    NDCG above 1.0. Passing `ideal_pool_doc_ids=None` computes IDCG across ALL judged
    documents for the query (recommended multi-system pooling).
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    deduped_ranked = _dedupe_preserve_order(ranked_doc_ids)[:k]
    actual_rels = [float(judgments.get(doc_id, 0.0)) for doc_id in deduped_ranked]
    if ideal_pool_doc_ids is None:
        pool_rels = sorted((float(v) for v in judgments.values()), reverse=True)
    else:
        pool_ids = set(ideal_pool_doc_ids) | set(deduped_ranked)
        pool_rels = sorted(
            (float(judgments.get(doc_id, 0.0)) for doc_id in pool_ids),
            reverse=True,
        )
    ideal = dcg_at_k(pool_rels, k)
    if ideal == 0.0:
        return 0.0
    return round(min(1.0, dcg_at_k(actual_rels, k) / ideal), 6)


def mrr_at_k(
    ranked_doc_ids: Sequence[str],
    judgments: Mapping[str, float],
    *,
    k: int = 10,
    min_relevant_grade: float = 2.0,
) -> float:
    """Compute Mean Reciprocal Rank@K for the first document meeting `min_relevant_grade`."""
    if k <= 0:
        raise ValueError("k must be positive.")
    deduped_ranked = _dedupe_preserve_order(ranked_doc_ids)[:k]
    for rank_idx, doc_id in enumerate(deduped_ranked, start=1):
        if float(judgments.get(doc_id, 0.0)) >= min_relevant_grade:
            return round(1.0 / rank_idx, 6)
    return 0.0


def build_multi_system_pool(
    runs_by_system: Mapping[str, Sequence[str]],
    *,
    depth: int = 10,
) -> list[str]:
    """Deduplicate top-`depth` candidate IDs across baseline and candidate search configs.

    Judging the union pool prevents evaluating a candidate system only on items
    originally surfaced by the baseline system (single-system pooling bias).
    """
    seen: set[str] = set()
    pooled: list[str] = []
    for system_name in sorted(runs_by_system):
        for doc_id in runs_by_system[system_name][:depth]:
            if doc_id not in seen:
                seen.add(doc_id)
                pooled.append(doc_id)
    return pooled
