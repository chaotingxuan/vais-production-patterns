# Reference 02: Hybrid Batch + Streaming Ingestion & Schema Resets

Load this reference when designing `ImportDocuments` bulk pipelines, streaming `CreateDocument`/`UpdateDocument`/`DeleteDocument` workers, quota coalescers, batch-vs.-streaming race mitigation, or immutable schema type migrations.

## 1. Documented Public `v1` `ImportDocuments` Byte & File Limits

| Source Type | Public `v1` Limit | `FULL` Allowed? | Extra Wire Rules |
| :--- | :--- | :---: | :--- |
| `InlineSource` | Max **100 documents** | **No** (`INVALID_ARGUMENT`) | `INCREMENTAL` only; `idField`/`autoGenerateIds` forbidden. |
| `GcsSource` (Structured: `""`, `document`, `custom`, `csv`, `avro`, `firestore_export`) | Max **100 URI patterns**, up to **1,000 matched files × 2 GiB** per file *(separate backend limits for `firestore_export`)* | Yes (single unsplit batch) | Every URI must start with `gs://`; `idField`/`autoGenerateIds` valid only on `custom`/`csv`/`avro`. |
| `GcsSource` (Unstructured: `content`, `content-with-faq-csv`) | Max **100,000 files × 200 MB** decimal (`200,000,000` bytes; plain text truncates at `2.5 MB`) | Yes (single unsplit batch) | `idField`/`autoGenerateIds` valid on `content-with-faq-csv`, not `content`. |
| `BigQuerySource` | Max **128 GiB** per table or partition | Yes (single unsplit batch) | `dataSchema` in `""`/`document`/`custom`; `idField`/`autoGenerateIds` valid only on `custom`. |

### `INCREMENTAL` vs. `FULL` Rules
- Both run **in-place** on the live branch with progressive visibility (unchanged docs skipped).
- **Never split a `FULL` import across sequential batches:** Each `FULL` job sweeps documents absent from that batch whose last-modified time predates job creation, wiping earlier batches.
- **Two-way mutual exclusion per branch:** `FULL` fails (`FAILED_PRECONDITION`) if any import LRO is active, AND `INCREMENTAL` fails if a `FULL` LRO is active. Multiple concurrent `INCREMENTAL` LROs are allowed.

## 2. Streaming `UpdateDocument` Constraints & Public Quotas
- Public `v1` RPC is **`UpdateDocument`** (HTTP `PATCH`) — there is no `PatchDocument`.
- **`allowMissing=true` + `updateMask` silently disables upsert:** The server ignores `allowMissing=true` whenever `updateMask` is present, returning `NOT_FOUND` on missing docs. Use `allowMissing=true` WITHOUT `updateMask` for idempotent full-document upserts, or `allowMissing=false` for masked updates.
- **`updateMask` accepts ONLY these top-level `Document` fields:** `id`, `aclInfo`, `structData`, `jsonData` (or proto snake_case `acl_info`, `struct_data`, `json_data`). Passing `content`, `parentDocumentId`, `derivedStructData`, or nested paths like `structData.title` fails with `INVALID_ARGUMENT`.
- **Public Write Quotas (per project, NOT per DataStore):**
  - Write API (`Create`/`Update`/`Delete`): **12,000 req/min** (60,000/min org).
  - Document Batch API: **100 req/min**.
  - Async Import API: **10 req/min** (50/min org), **300 pending LROs**.
  - Purge Documents API: **100 pending LROs**.
  - Per-Document Guidance: **<= 1 write/sec per `doc_id`** (exceeding triggers `RESOURCE_EXHAUSTED`, lock-contention `ABORTED`, or multi-minute hotspot deferral; `DeleteDocument` bypasses deferral).
- **Coalescer pattern:** Maintain a bounded per-`doc_id` coalescer enforcing `<= 1 QPS/doc`, monotonic `source_version` checks, idle eviction, and generation-guarded acks so failed `429`/`503` dispatches never drop updates.

## 3. Closing the Batch-Overwrites-Streaming Race (Edits & Deletes)
Public `v1` carries **no Last-Write-Wins timestamp or ETag**. Concurrent `ImportDocuments` can overwrite newer streaming edits OR resurrect deleted records.
- Start capturing CDC events (`UPSERT` + `DELETE` tombstones) **at or before `snapshot_epoch`** (warehouse export start time, NOT `ImportDocuments` call time).
- Back the watermark replay with a durable CDC stream (Kafka / Pub/Sub seek-to-timestamp) rather than memory only.
- After `ImportDocuments` LRO finishes, snapshot and drain pending upserts and deletes (handling fresh edits arriving mid-replay without wiping them).

## 4. 5-Step In-Place Schema Reset (Preserving `UserEvents`)
`UpdateSchema` allows adding fields, toggling annotations, and **same-depth `integer` -> `number` widening ONLY**. All other type changes, array-depth changes, or removals fail even on an empty DataStore.

Do **NOT** delete the DataStore (that severs historical `UserEvents`). Run:
1. Pause streaming writes and call `PurgeDocuments(filter="*", force=true)`. *(Zero search results during migration window; use a shadow store if zero-downtime SLA is required.)*
2. **Poll `PurgeDocuments` LRO until `done: true`** (mandatory barrier; otherwise `DeleteSchema` fails with `FAILED_PRECONDITION`).
3. Call `SchemaService.DeleteSchema` on `.../schemas/default_schema` (returns LRO; soft-deleted docs do not block it; writes between Steps 3 and 4 fail with `FAILED_PRECONDITION`).
4. Call `CreateSchema(schemaId="default_schema")` (returns LRO) with valid JSON Schema Draft 2020-12 root keys (`"$schema": "https://json-schema.org/draft/2020-12/schema"`, `"type": "object"`).
5. Re-import via `ImportDocuments` (1..100 `gs://` URIs or `BigQuerySource`) and resume streaming. Historical `UserEvents` remain intact and rejoin automatically by `document_id`.

## 5. `scripts/check_import_plan.py` JSON Input Schemas
Pass a JSON file (or `-` via stdin) with an `"operation"` key:
- `"import_bigquery"`: `{"operation": "import_bigquery", "table_size_bytes": 1000000, "data_schema": "custom", "id_field": "doc_id", "auto_generate_ids": false, "reconciliation_mode": "INCREMENTAL", "active_import_lros": 0, "active_full_lro": false}`
- `"import_gcs"`: `{"operation": "import_gcs", "gcs_uris": ["gs://bucket/*.jsonl"], "data_schema": "document", "matched_file_count": 10, "max_file_bytes": 1048576, "is_plain_text": false, "reconciliation_mode": "INCREMENTAL", "active_import_lros": 0, "active_full_lro": false}`
- `"import_inline"`: `{"operation": "import_inline", "document_count": 50, "reconciliation_mode": "INCREMENTAL"}`
- `"update_document"`: `{"operation": "update_document", "allow_missing": false, "update_mask": ["structData", "aclInfo"]}`
- `"schema_reset"`: `{"operation": "schema_reset", "new_schema": {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "properties": {}}, "reimport_gcs_uris": ["gs://bucket/*.jsonl"], "poll_purge_lro": true}` *(or `"reimport_bigquery_source": {"project_id": "...", "dataset_id": "...", "table_id": "...", "table_size_bytes": ...}`)*
