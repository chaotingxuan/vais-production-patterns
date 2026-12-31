"""Reciprocal Rank Fusion (RRF) for blending monolingual and cross-lingual result streams."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RankedDocument:
    """Normalized document record returned by a Google Cloud Agent Search stream.

    `doc_key` should be the globally unique document resource name (`document.name`)
    or `(datastore_id, doc_id)` so shared ISBNs / work IDs across separate language
    DataStores never collide and silently drop non-native editions.
    """

    doc_id: str
    title: str
    language_code: str
    stream: str
    native_rank: int
    metadata: dict[str, Any]
    doc_key: str = ""
    datastore_id: str = ""

    @property
    def canonical_key(self) -> str:
        if self.doc_key:
            return self.doc_key
        if self.datastore_id:
            return f"{self.datastore_id}:{self.doc_id}"
        return self.doc_id


@dataclass(frozen=True)
class FusedDocument:
    """Document merged across streams using weighted Reciprocal Rank Fusion."""

    doc_id: str
    doc_key: str
    datastore_id: str
    title: str
    language_code: str
    rrf_score: float
    source_streams: tuple[str, ...]
    native_ranks: dict[str, int]
    metadata: dict[str, Any]


def reciprocal_rank_fusion(
    streams: dict[str, list[RankedDocument]],
    *,
    k: int = 60,
    stream_weights: dict[str, float] | None = None,
    top_n: int = 20,
) -> list[FusedDocument]:
    """Fuse multiple ranked streams using weighted Reciprocal Rank Fusion.

    Deduplicates within each stream (keeping the best / lowest rank) so a duplicate
    entry in a single stream never double-counts its score, and keys documents by
    `doc.canonical_key` so identical `doc_id`s across different DataStores do not collide.

    Formula:
        score(d) = sum_{s in streams} weight[s] / (k + best_rank_s(d))
    """
    if k <= 0:
        raise ValueError("RRF smoothing constant k must be positive.")

    weights = stream_weights or {name: 1.0 for name in streams}
    scores: dict[str, float] = {}
    first_seen: dict[str, RankedDocument] = {}
    doc_streams: dict[str, list[str]] = {}
    doc_ranks: dict[str, dict[str, int]] = {}

    for stream_name, docs in streams.items():
        weight = weights.get(stream_name, 1.0)
        if weight <= 0:
            continue

        # Deduplicate within this stream, retaining the best (lowest) rank per canonical key.
        best_in_stream: dict[str, tuple[int, RankedDocument]] = {}
        for idx, doc in enumerate(docs, start=1):
            rank = doc.native_rank if doc.native_rank > 0 else idx
            key = doc.canonical_key
            prev = best_in_stream.get(key)
            if prev is None or rank < prev[0]:
                best_in_stream[key] = (rank, doc)

        for key, (rank, doc) in best_in_stream.items():
            scores[key] = scores.get(key, 0.0) + (weight / (k + rank))
            if key not in first_seen:
                first_seen[key] = doc
            doc_streams.setdefault(key, []).append(stream_name)
            doc_ranks.setdefault(key, {})[stream_name] = rank

    ordered = sorted(
        scores.items(),
        key=lambda item: (
            -item[1],
            min(doc_ranks[item[0]].values()),
            item[0],
        ),
    )

    fused: list[FusedDocument] = []
    for key, score in ordered[:top_n]:
        base = first_seen[key]
        fused.append(
            FusedDocument(
                doc_id=base.doc_id,
                doc_key=key,
                datastore_id=base.datastore_id,
                title=base.title,
                language_code=base.language_code,
                rrf_score=round(score, 6),
                source_streams=tuple(doc_streams[key]),
                native_ranks=dict(doc_ranks[key]),
                metadata=dict(base.metadata),
            )
        )
    return fused
