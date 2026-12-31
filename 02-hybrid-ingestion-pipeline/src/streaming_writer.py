"""Streaming UpdateDocument/DeleteDocument builders, per-document coalescer, and reconciler.

Addresses three verified Google Cloud Agent Search v1 streaming realities:
  1. Public v1 uses `UpdateDocument` (HTTP PATCH), NOT `PatchDocument`.
     - Combining `allowMissing=true` with `updateMask` does NOT reject up front with
       INVALID_ARGUMENT: the server silently disables upsert whenever `updateMask` is
       present, so existing docs succeed while missing docs fail with `NOT_FOUND`.
     - `updateMask` accepts ONLY top-level `Document` fields (`id`, `aclInfo`, `structData`,
       `jsonData`); nested sub-paths like `structData.title` fail with INVALID_ARGUMENT.
  2. Public write quotas are enforced per-project (12,000 writes/min) and per-document
     (avoid exceeding 1 write/sec on the same doc ID to prevent RESOURCE_EXHAUSTED and
     sustained single-document hotspot deferral).
  3. Public v1 has NO LWW timestamp or ETag: an in-flight bulk `ImportDocuments` job can
     silently overwrite newer streaming `UpdateDocument` writes OR resurrect deleted docs
     unless the pipeline captures both UPSERT and DELETE tombstones starting at/before
     the warehouse export snapshot timestamp and replays them after the bulk LRO completes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable

ALLOWED_DOCUMENT_UPDATE_MASK_PATHS = frozenset({"id", "aclInfo", "structData", "jsonData"})


def build_update_document_request(
    *,
    document_url: str,
    document_body: dict[str, Any],
    allow_missing: bool = True,
    update_mask: list[str] | None = None,
) -> dict[str, Any]:
    """Construct a valid public v1 `UpdateDocument` (HTTP PATCH) request."""
    if allow_missing and update_mask:
        raise ValueError(
            "Do not combine `allowMissing=true` with `updateMask`: Discovery Engine v1 "
            "silently ignores `allowMissing=true` whenever `updateMask` is present, causing "
            "existing docs to succeed while missing docs fail with NOT_FOUND. Use "
            "`allowMissing=true` without `updateMask` for full upserts, or `allowMissing=false` "
            "for top-level container patches."
        )
    if update_mask:
        invalid_paths = [p for p in update_mask if p not in ALLOWED_DOCUMENT_UPDATE_MASK_PATHS]
        if invalid_paths:
            raise ValueError(
                f"Invalid updateMask path(s) {invalid_paths}. Public v1 UpdateDocument only "
                f"accepts top-level Document fields {sorted(ALLOWED_DOCUMENT_UPDATE_MASK_PATHS)} "
                "(nested paths like 'structData.title' fail with INVALID_ARGUMENT)."
            )

    params: dict[str, str] = {"allowMissing": str(allow_missing).lower()}
    if update_mask:
        params["updateMask"] = ",".join(update_mask)
    return {
        "method": "PATCH",
        "url": document_url,
        "params": params,
        "body": document_body,
    }


def build_delete_document_request(*, document_url: str) -> dict[str, Any]:
    """Construct a valid public v1 `DeleteDocument` (HTTP DELETE) request."""
    return {
        "method": "DELETE",
        "url": document_url,
        "params": {},
        "body": None,
    }


@dataclass
class _PendingEntry:
    payload: dict[str, Any]
    generation: int
    source_version: float | None = None


@dataclass
class PerDocumentWriteCoalescer:
    """Coalesces rapid edits to the same doc ID so writes stay <= 1 QPS/doc.

    Features bounded memory (evicting idle `_last_sent_at` timestamps), monotonic clock
    tracking, monotonic `source_version` checks against both pending AND already-dispatched
    versions, in-flight dispatch guards, and generation-tracked ack-after-dispatch so
    transient HTTP 429/503 errors never drop updates.
    """

    min_interval_seconds: float = 1.05
    eviction_ttl_seconds: float = 3600.0
    max_tracked_docs: int = 100_000
    _last_sent_at: dict[str, float] = field(default_factory=dict)
    _last_sent_version: dict[str, float] = field(default_factory=dict)
    _pending: dict[str, _PendingEntry] = field(default_factory=dict)
    _in_flight: set[str] = field(default_factory=set)
    _next_gen: int = 0

    def _next_generation(self) -> int:
        self._next_gen += 1
        return self._next_gen

    def _evict_stale(self, now_monotonic: float) -> None:
        cutoff = now_monotonic - self.eviction_ttl_seconds
        if len(self._last_sent_at) > self.max_tracked_docs or any(
            ts < cutoff for ts in self._last_sent_at.values()
        ):
            stale_ids = [
                doc_id
                for doc_id, ts in self._last_sent_at.items()
                if ts < cutoff and doc_id not in self._pending and doc_id not in self._in_flight
            ]
            for doc_id in stale_ids:
                self._last_sent_at.pop(doc_id, None)
                self._last_sent_version.pop(doc_id, None)

        if len(self._last_sent_at) > self.max_tracked_docs:
            evictable = sorted(
                (ts, doc_id)
                for doc_id, ts in self._last_sent_at.items()
                if doc_id not in self._pending and doc_id not in self._in_flight
            )
            overflow = len(self._last_sent_at) - self.max_tracked_docs
            for _, doc_id in evictable[:overflow]:
                self._last_sent_at.pop(doc_id, None)
                self._last_sent_version.pop(doc_id, None)

    def submit(
        self,
        doc_id: str,
        payload: dict[str, Any],
        *,
        now_monotonic: float | None = None,
        source_version: float | None = None,
    ) -> dict[str, Any] | None:
        """Return payload to dispatch immediately if cooldown passed, else coalesce in buffer."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        self._evict_stale(now)

        # Reject out-of-order older version against BOTH last dispatched and currently pending versions.
        if source_version is not None:
            sent_v = self._last_sent_version.get(doc_id)
            if sent_v is not None and source_version < sent_v:
                return None
            existing = self._pending.get(doc_id)
            if existing is not None and existing.source_version is not None and source_version < existing.source_version:
                return None

        last = self._last_sent_at.get(doc_id)
        if doc_id not in self._in_flight and (last is None or (now - last) >= self.min_interval_seconds):
            self._last_sent_at[doc_id] = now
            if source_version is not None:
                self._last_sent_version[doc_id] = source_version
            self._pending.pop(doc_id, None)
            return payload

        self._pending[doc_id] = _PendingEntry(
            payload=payload,
            generation=self._next_generation(),
            source_version=source_version,
        )
        return None

    def record_send_failure(
        self,
        doc_id: str,
        payload: dict[str, Any],
        *,
        source_version: float | None = None,
    ) -> None:
        """Re-queue a failed immediate dispatch without overwriting a newer pending version."""
        existing = self._pending.get(doc_id)
        if (
            existing is not None
            and source_version is not None
            and existing.source_version is not None
            and source_version < existing.source_version
        ):
            return
        if existing is None or (
            source_version is not None
            and (existing.source_version is None or source_version >= existing.source_version)
        ):
            self._pending[doc_id] = _PendingEntry(
                payload=payload,
                generation=self._next_generation(),
                source_version=source_version,
            )

    def poll_ready(self, *, now_monotonic: float | None = None) -> list[tuple[str, dict[str, Any]]]:
        """Peek all non-in-flight coalesced documents whose cooldown has elapsed."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        ready: list[tuple[str, dict[str, Any]]] = []
        for doc_id, entry in self._pending.items():
            if doc_id in self._in_flight:
                continue
            last = self._last_sent_at.get(doc_id, float("-inf"))
            if (now - last) >= self.min_interval_seconds:
                ready.append((doc_id, entry.payload))
        return ready

    def ack_sent(
        self,
        doc_id: str,
        *,
        generation: int,
        source_version: float | None = None,
        now_monotonic: float | None = None,
    ) -> None:
        """Acknowledge a successful HTTP dispatch; keep pending if a newer generation arrived."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        self._last_sent_at[doc_id] = now
        if source_version is not None:
            prev_v = self._last_sent_version.get(doc_id)
            if prev_v is None or source_version >= prev_v:
                self._last_sent_version[doc_id] = source_version
        current = self._pending.get(doc_id)
        if current is not None and current.generation == generation:
            self._pending.pop(doc_id, None)

    async def dispatch_ready(
        self,
        send_fn: Callable[[str, dict[str, Any]], Awaitable[None]],
        *,
        now_monotonic: float | None = None,
    ) -> list[str]:
        """Dispatch ready coalesced updates with in-flight guards & generation-safe acks."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        snapshot: list[tuple[str, _PendingEntry]] = []
        for doc_id, entry in list(self._pending.items()):
            if doc_id in self._in_flight:
                continue
            last = self._last_sent_at.get(doc_id, float("-inf"))
            if (now - last) >= self.min_interval_seconds:
                snapshot.append((doc_id, entry))

        sent_ids: list[str] = []
        for doc_id, entry in snapshot:
            self._in_flight.add(doc_id)
            try:
                await send_fn(doc_id, entry.payload)
                self.ack_sent(
                    doc_id,
                    generation=entry.generation,
                    source_version=entry.source_version,
                    now_monotonic=now,
                )
                sent_ids.append(doc_id)
            finally:
                self._in_flight.discard(doc_id)
        self._evict_stale(now)
        return sent_ids


class StreamingOp(str, Enum):
    UPSERT = "UPSERT"
    DELETE = "DELETE"


UpsertFn = Callable[[str, dict[str, Any]], Awaitable[None]]
DeleteFn = Callable[[str], Awaitable[None]]


class BatchStreamingReconciler:
    """Prevents an in-flight bulk ImportDocuments job from overwriting newer streaming writes
    or resurrecting deleted documents.

    Workflow:
      1. Call `begin_bulk_window(snapshot_epoch)` AT OR BEFORE the warehouse export begins
         (NOT right before `ImportDocuments`) so edits during the export gap are captured.
         In production, back this state with a durable CDC log (Kafka/Pub/Sub) queried by
         `event_epoch >= snapshot_epoch` to survive worker restarts.
      2. Every streaming `UpdateDocument` calls `record_streaming_write(...)` and every
         `DeleteDocument` calls `record_streaming_delete(...)`.
      3. Once the bulk ImportDocuments LRO finishes, call `replay_after_bulk(upsert_fn, delete_fn)`
         (optionally with `drain_all=True` to loop until `has_pending` is False) to re-apply
         the latest UPSERT or DELETE tombstone per touched ID without dropping same-epoch
         or concurrent mutations arriving during replay.
    """

    def __init__(self) -> None:
        self._bulk_snapshot_epoch: float | None = None
        self._seq: int = 0
        # doc_id -> (event_epoch, monotonic_seq, op, payload)
        self._touched_during_bulk: dict[str, tuple[float, int, StreamingOp, dict[str, Any] | None]] = {}

    @property
    def has_pending(self) -> bool:
        return bool(self._touched_during_bulk)

    @property
    def window_open(self) -> bool:
        return self._bulk_snapshot_epoch is not None

    def begin_bulk_window(self, snapshot_epoch: float) -> None:
        """Open capture window at/before warehouse snapshot export time."""
        self._bulk_snapshot_epoch = snapshot_epoch
        self._touched_during_bulk.clear()

    def record_streaming_write(
        self,
        doc_id: str,
        latest_doc: dict[str, Any],
        *,
        event_epoch: float,
    ) -> bool:
        if self._bulk_snapshot_epoch is None or event_epoch < self._bulk_snapshot_epoch:
            return False
        prev = self._touched_during_bulk.get(doc_id)
        if prev is None or event_epoch >= prev[0]:
            self._seq += 1
            self._touched_during_bulk[doc_id] = (event_epoch, self._seq, StreamingOp.UPSERT, latest_doc)
        return True

    def record_streaming_delete(
        self,
        doc_id: str,
        *,
        event_epoch: float,
    ) -> bool:
        """Record a DeleteDocument tombstone so a stale bulk snapshot cannot resurrect it."""
        if self._bulk_snapshot_epoch is None or event_epoch < self._bulk_snapshot_epoch:
            return False
        prev = self._touched_during_bulk.get(doc_id)
        if prev is None or event_epoch >= prev[0]:
            self._seq += 1
            self._touched_during_bulk[doc_id] = (event_epoch, self._seq, StreamingOp.DELETE, None)
        return True

    async def replay_after_bulk(
        self,
        upsert_fn: UpsertFn,
        delete_fn: DeleteFn | None = None,
        *,
        drain_all: bool = False,
        max_passes: int = 10,
    ) -> list[tuple[str, StreamingOp]]:
        """Replay captured UPSERTs and DELETE tombstones using monotonic sequence guards.

        Because each entry is tracked by a unique monotonic sequence token (not timestamp
        alone), even a same-epoch mutation arriving mid-replay is preserved for a follow-up
        pass. Set `drain_all=True` to loop automatically until `has_pending` is False.
        """
        replayed: list[tuple[str, StreamingOp]] = []
        passes = 0
        try:
            while True:
                passes += 1
                snapshot = sorted(self._touched_during_bulk.items(), key=lambda kv: kv[0])
                for doc_id, (_epoch, recorded_seq, op, doc) in snapshot:
                    if op == StreamingOp.DELETE:
                        if delete_fn is None:
                            raise ValueError(
                                f"Cannot replay DELETE tombstone for {doc_id!r} without delete_fn."
                            )
                        await delete_fn(doc_id)
                    else:
                        assert doc is not None
                        await upsert_fn(doc_id, doc)

                    replayed.append((doc_id, op))
                    current = self._touched_during_bulk.get(doc_id)
                    if current is not None and current[1] == recorded_seq:
                        self._touched_during_bulk.pop(doc_id, None)

                if not drain_all or not self._touched_during_bulk or passes >= max_passes:
                    break
        finally:
            if not self._touched_during_bulk:
                self._bulk_snapshot_epoch = None
        return replayed
