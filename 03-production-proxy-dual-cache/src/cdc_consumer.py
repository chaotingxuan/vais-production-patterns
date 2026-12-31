"""CDC dual-write consumer stub decoupling volatile attributes from Google Cloud Agent Search semantic indexing.

In production, this worker runs on Cloud Run consuming Pub/Sub messages bridged
from an upstream Kafka CDC topic:
  - Write #1 (Always, <50ms freshness): Upsert (or delete) volatile attributes
    (price, seats_remaining, status) in Redis/Memorystore with monotonic updated_at CAS.
  - Write #2 (Conditional): Call Agent Search `UpdateDocument` (or `DeleteDocument`)
    ONLY when indexed semantic/filter attributes changed (including `description`),
    avoiding per-document 1 QPS write limits and multi-minute hotspot deferral on
    high-churn price ticks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal

from .cache import DualCacheStore

VOLATILE_FIELDS = frozenset({"min_price_usd", "seats_remaining", "status", "updated_at"})
INDEXED_FIELDS = frozenset(
    {
        "title",
        "description",
        "entity_type",
        "venue_name",
        "city",
        "genre",
        "event_start_epoch",
        "popularity_score",
    }
)


@dataclass(frozen=True)
class CatalogCDCEvent:
    """Normalized Change Data Capture record from the core marketplace catalog."""

    doc_id: str
    changed_fields: frozenset[str]
    live_state: dict[str, Any]
    index_document: dict[str, Any]
    op: Literal["upsert", "delete"] = "upsert"


AgentSearchUpsertFn = Callable[[str, dict[str, Any]], Awaitable[None]]
AgentSearchDeleteFn = Callable[[str], Awaitable[None]]


async def process_cdc_event(
    event: CatalogCDCEvent,
    dual_cache: DualCacheStore,
    agent_search_upsert: AgentSearchUpsertFn,
    agent_search_delete: AgentSearchDeleteFn | None = None,
) -> dict[str, bool]:
    """Dual-write hot state to Redis immediately; mutate Agent Search only when needed."""
    if event.op == "delete":
        wrote_redis = await dual_cache.delete_live_item(event.doc_id)
        wrote_agent_search = False
        if agent_search_delete is not None:
            await agent_search_delete(event.doc_id)
            wrote_agent_search = True
        return {"wrote_redis": wrote_redis, "wrote_agent_search": wrote_agent_search}

    # Write #1: Always refresh hot hydration cache (<50ms freshness) with monotonic CAS guard.
    wrote_redis = await dual_cache.upsert_live_item(event.doc_id, event.live_state)

    # Write #2: Skip Agent Search UpdateDocument on pure price/inventory ticks or stale retries.
    wrote_agent_search = False
    if wrote_redis and (event.changed_fields & INDEXED_FIELDS):
        await agent_search_upsert(event.doc_id, event.index_document)
        wrote_agent_search = True

    return {"wrote_redis": wrote_redis, "wrote_agent_search": wrote_agent_search}
