#### GOOGLE CLOUD AGENT SEARCH: PRODUCTION BEST PRACTICES · PART 2 OF 5

# Hybrid Ingestion in Agent Search: Batch vs. Streaming Without Race Conditions

*Why enterprise search catalogs break when teams treat bulk imports and real-time streaming as independent pipelines, covering real byte and file batch caps, `UpdateDocument` upsert behavior, the batch-overwrites-streaming race (and deleted-doc resurrection), single-document hotspot deferral, and history-preserving schema resets.*

> **Series: Google Cloud Agent Search: Production Best Practices**
> - Part 1: Google Cloud Agent Search + AI Overviews: API Patterns Beyond the Quickstart
> - **Part 2 (This Post): Hybrid Ingestion in Agent Search: Batch vs. Streaming Without Race Conditions**
> - Part 3: The Production Proxy Pattern for Agent Search: Pagination, Dual-Cache & FinOps
> - Part 4: Test-Driven Agent Search: Benchmarks, LLM Judges & Safe Rank Tuning
> - Part 5: Architecting Multilingual Agent Search at 400M+ Scale
>
> *Disclaimer: Views and reference patterns here are my own and do not necessarily represent the views of Google. All examples use anonymized reference architectures and public Google Cloud Discovery Engine v1 APIs. Companion code is open-sourced in [`vais-production-patterns/02-hybrid-ingestion-pipeline/`](https://github.com/chaotingxuan/vais-production-patterns/tree/main/02-hybrid-ingestion-pipeline).*

---

## Why Neither Batch Alone Nor Streaming Alone Works at Scale

Consider a high-churn digital media catalog serving tens of millions of articles, videos, and metadata records on **[Agent Search](https://docs.cloud.google.com/generative-ai-app-builder/docs)** on Gemini Enterprise Agent Platform (Google Cloud Agent Search).

- If you rely **only on nightly batch imports** (`ImportDocuments`), newly published articles, editorial corrections, and takedowns sit stale for hours.
- If you rely **only on real-time streaming** (`UpdateDocument`), backfilling 10 million records after a taxonomy change runs straight into per-project write quotas and takes days.

Most large-scale production deployments end up running a **Hybrid Ingestion Pipeline**: bulk `ImportDocuments` for historical loads and periodic reconciliation, paired with event-driven `CreateDocument`, `UpdateDocument`, and `DeleteDocument` calls from the [Discovery Engine REST API](https://docs.cloud.google.com/generative-ai-app-builder/docs/reference/rest) for sub-minute freshness.

Running both paths against the same DataStore introduces four operational failure modes that rarely appear in quickstart guides. Understanding how the Agent Search ingestion pipeline behaves under the hood turns a fragile dual-write setup into a resilient system.

---

## 1. Ingestion Write Paths vs. Asynchronous Indexing and Serving

Teams coming from self-managed Elasticsearch or Apache Solr often ask whether a heavy streaming burst will trigger Lucene-style segment compaction and stall live search P99 latency.

Google Cloud Agent Search works differently. Ingestion decouples the **managed document store** from **live search serving** through asynchronous indexing queues:

![Figure 1: Hybrid Ingestion Write Paths vs. Asynchronous Indexing and Serving](../diagrams/part2_hybrid_ingestion_pipeline.png)
*Figure 1: Bulk (`ImportDocuments`) and streaming (`UpdateDocument` / `DeleteDocument`) write paths both commit to the Managed Document Store and drain through shared asynchronous indexing workers into the Live Search Index.*

Two architectural consequences flow directly from this model:
1. **Bursts cause freshness lag and API 429s, not query compaction stalls:** Because writes commit to the document store and drain asynchronously through shared project indexing workers, heavy write bursts surface as `HTTP 429 / RESOURCE_EXHAUSTED`, lock-contention `ABORTED` retries, or indexing backlog lag rather than P99 search latency spikes. Monitor your end-to-end document-to-search freshness latency directly via synthetic canary writes.
2. **Live index convergence follows the document store, not writer order:** Even when bulk and streaming indexing messages race for the same document ID, per-document concurrency serialization ensures the live index converges to the winning committed state in the document store. The real risk happens *earlier*, when both writers race to commit to the document store itself.

---

## 2. Real `ImportDocuments` Limits and `INCREMENTAL` vs. `FULL` Reconciliation

First, discard the common rule of thumb that bulk imports are capped at "1M–5M documents per batch." Discovery Engine `v1` enforces **byte and file limits**, not an arbitrary multi-million-document batch ceiling:

| Source Type | Documented Public `v1` Limit | `FULL` Mode Allowed? |
| :--- | :--- | :---: |
| **`InlineSource`** | Max **100 documents** per request | **No** (`INVALID_ARGUMENT`) |
| **`GcsSource` (Structured: `document`, `custom`, `csv`, or default)** | Max **100 URI patterns**, up to **1,000 matched files × 2 GiB** per file | Yes (single unsplit batch only) |
| **`GcsSource` (Unstructured: `content`)** | Max **100,000 files × 200 MB** decimal (`200,000,000` bytes; plain text truncates at **2.5 MB**) | Yes (single unsplit batch only) |
| **`BigQuerySource`** | Max **128 GiB** per table or partition | Yes (single unsplit batch only) |

### How `INCREMENTAL` and `FULL` Execute

Neither mode swaps an offline shadow branch atomically. **Both modes run in-place on the live branch**:

- **Unchanged documents stay online:** Both modes diff incoming records against stored documents and skip unchanged rows without re-indexing them.
- **Progressive, non-atomic visibility:** New and modified records become searchable as they index, while in `FULL` mode obsolete records remain visible until the post-import delete stage finishes. Because both bulk and streaming queues share your project's indexing workers, large catalog churn drains progressively. For example, at an illustrative sustained indexing rate of `200` docs/sec, **1 million changed or deleted documents take ~1.4 hours** to drain (`estimate_indexing_hours` in `src/batch_planner.py`).
- **Three strict `FULL` reconciliation rules:**
  1. **Do not split a `FULL` import across multiple sequential batches:** Each `FULL` job sweeps and deletes documents absent from that batch whose last-modified timestamp predates when the `FULL` import job was created, so Batch 2 will wipe out Batch 1. *(Corollary: an obsolete document touched by a streaming write after the `FULL` import job starts will not be swept by that `FULL` job.)*
  2. **Mutually exclusive per branch in both directions:** A `FULL` import fails with `FAILED_PRECONDITION` if another import Long-Running Operation (LRO) is running on the same branch, and starting an `INCREMENTAL` import while a `FULL` LRO is running on the same branch is also rejected (`batch_planner.py` guards both directions). Multiple concurrent `INCREMENTAL` LROs are permitted.
  3. **Use `INCREMENTAL` plus explicit `DeleteDocument` for daily syncs:** Reserve `FULL` for scheduled single-snapshot reconciliation windows where the entire catalog fits inside one valid Cloud Storage or BigQuery batch.

---

## 3. Streaming API Constraints, Public Quotas, and the Batch-Overwrites-Streaming Race

### Two `UpdateDocument` Behaviors That Break Real Pipelines

Public Discovery Engine `v1` exposes `CreateDocument`, **`UpdateDocument` (HTTP `PATCH`)**, and `DeleteDocument` (there is no `PatchDocument` RPC). Watch two subtle validation rules encoded in `src/streaming_writer.py`:

> **Rule 1 (`allowMissing=true` + `updateMask` silently disables upsert):** Combining `allowMissing=true` with `updateMask` does **not** fail up front with `INVALID_ARGUMENT`. Instead, the server ignores `allowMissing=true` whenever `updateMask` is present, so existing documents update cleanly while any missing document fails with **`NOT_FOUND`**. That behavior is easy to miss in staging when testing only against pre-loaded records. Use `allowMissing=true` without `updateMask` for idempotent full-document upserts, or `allowMissing=false` when sending masked updates.
>
> **Rule 2 (`updateMask` accepts only top-level `Document` fields):** Passing a nested JSON property path like `updateMask=structData.title` fails with `INVALID_ARGUMENT`. Public `v1` allows only top-level `Document` fields (`id`, `aclInfo`, `structData`, `jsonData`). As a result, `updateMask` replaces an entire top-level container (for example, updating `aclInfo` without touching `structData`), rather than an individual key inside `structData`.

### Documented Public Quotas and Hotspot Protection

Streaming write quotas (managed via [Cloud Quotas](https://docs.cloud.google.com/docs/quotas)) are enforced **per project** and **per document ID**, so splitting writes across extra DataStores inside the same project does not multiply write throughput:

| Enforcement Layer | Documented Public `v1` Limit / Guidance | Scope | What Happens When Exceeded |
| :--- | :--- | :--- | :--- |
| Public Write API (`Create` / `Update` / `Delete`) | **12,000 req/min** (60,000/min org) | Per project | `HTTP 429 / RESOURCE_EXHAUSTED` |
| Public Document Batch API | **100 req/min** (`DocumentBatchRequestsPerMinutePerProject`) | Per project | `HTTP 429 / RESOURCE_EXHAUSTED` |
| Public Async Import API | **10 req/min** (50/min org); **300 pending LROs** | Per project | `HTTP 429 / RESOURCE_EXHAUSTED` |
| Public Purge Documents API | **100 pending LROs** | Per project | `HTTP 429 / RESOURCE_EXHAUSTED` |
| Per-Document Write Rate Guidance | **<= 1 write/sec on the same `doc_id`** | Per document | `RESOURCE_EXHAUSTED` / lock-contention `ABORTED` |
| Shared Indexing Workers and Hot-Document Protection | Adaptive per-project drain and per-document hotspot deferral *(internal thresholds subject to change)* | Project / doc | **Temporary freshness lag;** sustained rapid bursts on a single `doc_id` defer intermediate updates into a multi-minute cooldown before redelivering the latest state (`DeleteDocument` bypasses deferral) |

That final behavior is why volatile attributes like live ticket prices or view counters belong in Redis (Part 3), and why streaming workers benefit from a **bounded, monotonic per-document write coalescer** (`PerDocumentWriteCoalescer` in `src/streaming_writer.py`). The companion coalescer caps outbound writes at `<= 1 QPS` per `doc_id`, evicts idle timestamps so memory stays bounded on 10M+ catalogs, guards against out-of-order events via `source_version`, and pops a pending document only *after* the HTTP dispatch succeeds so transient `429`/`503` errors do not drop an update.

### Closing Both Sides of the Batch-vs.-Streaming Race (Edits and Deletes)

Bulk `ImportDocuments` does **not** block concurrent streaming `UpdateDocument` or `DeleteDocument` calls, and public `v1` carries **no Last-Write-Wins timestamp or ETag**. That creates two data-consistency hazards:

1. **Stale overwrite:** A warehouse export snapshot is cut at `02:00`, a breaking editorial update streams at `02:05`, and the bulk job writes that document ID at `02:12` — overwriting the `02:05` streaming write with stale `02:00` data.
2. **Zombie document resurrection:** An editorial takedown calls `DeleteDocument` at `02:05`, and the `02:00` bulk snapshot re-imports that document at `02:12`, resurrecting a deleted record in live search.

The clean engineering fix is a **Watermark Replay Reconciler** (`BatchStreamingReconciler` in `src/streaming_writer.py`) that starts capturing **at or before `snapshot_epoch` (when the warehouse export begins, not right before `ImportDocuments`)** and tracks both `UPSERT` payloads and `DELETE` tombstones:

```python
class BatchStreamingReconciler:
    def begin_bulk_window(self, snapshot_epoch: float) -> None:
        self._bulk_snapshot_epoch = snapshot_epoch
        self._touched_during_bulk.clear()

    def record_streaming_write(
        self, doc_id: str, latest_doc: dict[str, Any], *, event_epoch: float
    ) -> bool:
        if self._bulk_snapshot_epoch is None or event_epoch < self._bulk_snapshot_epoch:
            return False
        prev = self._touched_during_bulk.get(doc_id)
        if prev is None or event_epoch >= prev[0]:
            self._touched_during_bulk[doc_id] = (event_epoch, StreamingOp.UPSERT, latest_doc)
        return True

    def record_streaming_delete(self, doc_id: str, *, event_epoch: float) -> bool:
        if self._bulk_snapshot_epoch is None or event_epoch < self._bulk_snapshot_epoch:
            return False
        prev = self._touched_during_bulk.get(doc_id)
        if prev is None or event_epoch >= prev[0]:
            self._touched_during_bulk[doc_id] = (event_epoch, StreamingOp.DELETE, None)
        return True
```

In production, back this watermark replay with a durable Change Data Capture (CDC) log (such as Apache Kafka or Cloud Pub/Sub seek-to-timestamp from `snapshot_epoch`) rather than purely in-process memory so worker restarts mid-import do not lose the replay set. When `replay_after_bulk(upsert_fn, delete_fn)` runs after the `ImportDocuments` LRO finishes, it snapshots the pending map before awaiting so fresh streaming edits arriving *during* replay are preserved rather than wiped.

---

## 4. Changing Immutable Schema Field Types Without Losing `UserEvents`

Suppose your media catalog originally ingested `duration_seconds` as a `string`, and now product wants numeric range filters (`duration_seconds >= 1800`).

In Discovery Engine `v1`, `UpdateSchema` lets you add new fields and toggle annotations, **but for an existing field's type it permits only same-depth `integer`-to-`number` widening**. Other type changes (`string` to `integer`), array-depth changes (`scalar` to `array` or vice versa), and field removals fail — even on an empty DataStore. Also ensure every schema payload includes the mandatory JSON Schema 2020-12 root keywords (`"$schema": "https://json-schema.org/draft/2020-12/schema"` and `"type": "object"`), or `CreateSchema` and `UpdateSchema` return HTTP 400.

A common mistake here is **deleting and recreating the DataStore**. Doing so severs the DataStore identity that binds your historical `UserEvents` to catalog documents for Personalization and events-based reranking.

Instead, run the verified **in-place DataStore reset** (`plan_schema_type_change` in `src/schema_migration.py`):

1. **Pause streaming ingestion and run `PurgeDocuments(filter="*", force=true)`:** Soft-deletes active rows and clears the live index. *(Note: Search returns zero results during the migration window; route live traffic to a warm shadow store if zero-downtime service levels are required.)*
2. **Poll the `PurgeDocuments` LRO until `done: true` (mandatory barrier):** `PurgeDocuments` is asynchronous and can take hours on large catalogs. Calling `DeleteSchema` before the Purge LRO finishes fails with `FAILED_PRECONDITION`.
3. **Call `SchemaService.DeleteSchema` on `.../schemas/default_schema`:** Once Purge finishes, `DeleteSchema` checks strictly for active documents; soft-deleted rows do not block deletion. *(Note: Any write arriving between Step 3 and Step 4 fails with `FAILED_PRECONDITION: does not contain any schema`.)*
4. **Call `CreateSchema(schemaId="default_schema")`:** Restores `default_schema` with `duration_seconds` typed as `integer` (and valid `$schema` and `type: "object"` root fields).
5. **Re-import the catalog via `ImportDocuments` (Cloud Storage or BigQuery) and resume streaming.**

**How this preserves `UserEvents`:** Historical `UserEvents` live in separate event storage that `PurgeDocuments` does not delete. Previously joined warehouse events retain their historical point-in-time snapshot, unjoined recent events retry joining for up to 15 days, and downstream catalog-keyed training pipelines rejoin your historical clicks to the fresh documents by `document_id` inside the same DataStore.

---

## 4 Takeaways for Production Search Data Engineers

1. **Size bulk imports by bytes and files, not document count:** Respect `128 GiB` per BigQuery table or partition, `100` URI patterns / up to `1,000 × 2 GiB` structured Cloud Storage files, decimal `200 MB` unstructured files (`2.5 MB` plain text), and `100` docs inline. Avoid splitting a `FULL` reconciliation or overlapping `FULL` and `INCREMENTAL` LROs on the same branch.
2. **Respect `UpdateDocument` constraints and coalesce to `<= 1 QPS` per `doc_id`:** Do not combine `allowMissing=true` with `updateMask` (which causes `NOT_FOUND` on missing docs), pass only top-level `Document` fields in `updateMask`, and coalesce bursts with bounded memory and retry-aware acks to avoid `RESOURCE_EXHAUSTED` and multi-minute hotspot deferral.
3. **Capture both `UPSERT` and `DELETE` tombstones starting at warehouse export time:** Because public `v1` has no Last-Write-Wins timestamp or ETag, open your CDC watermark before the bulk snapshot cuts and replay touched upserts and deletes once `ImportDocuments` finishes.
4. **Avoid deleting a DataStore just to fix a schema field type:** Run `PurgeDocuments`, poll the LRO to `done: true`, call `DeleteSchema`, call `CreateSchema` (with `$schema` and `type: "object"`), and re-run `ImportDocuments` to fix immutable types while keeping your DataStore's `UserEvents` intact.

---

## Next Steps

- **Run the companion code:** Explore the batch limit validators, `UpdateDocument`/`DeleteDocument` builders, bounded monotonic per-document coalescers, upsert-and-delete watermark reconcilers, schema reset planners, and `pytest` suite in [`vais-production-patterns/02-hybrid-ingestion-pipeline/`](https://github.com/chaotingxuan/vais-production-patterns/tree/main/02-hybrid-ingestion-pipeline).
- **Automate your ingestion pipelines with our Agent Skill:** Avoid downstream schema and sync gotchas by installing the `google-cloud-agent-search` skill in your coding assistant via `npx skills add chaotingxuan/vais-production-patterns -a antigravity`. Its built-in `check_import_plan.py` validator and Part 2 references help your AI agent catch BigQuery/GCS schema conflicts and duplicate-ID edge cases before they hit production.
- **Review the official docs:** Check the [Agent Search documentation](https://docs.cloud.google.com/generative-ai-app-builder/docs), the [Discovery Engine REST API reference](https://docs.cloud.google.com/generative-ai-app-builder/docs/reference/rest), and [Cloud Quotas documentation](https://docs.cloud.google.com/docs/quotas).
- **Continue the series:** Read **Part 3: The Production Proxy Pattern for Agent Search: Pagination, Dual-Cache & FinOps** to see how volatile attributes and traffic spikes are handled on the read path.
