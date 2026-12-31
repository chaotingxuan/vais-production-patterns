# Part 2: Hybrid Batch + Streaming Ingestion Pipeline for Google Cloud Agent Search

Companion code for **Part 2: Hybrid Ingestion in Agent Search: Batch vs. Streaming Without Race Conditions**.

## What This Module Demonstrates
1. **Verified Byte/File Batch Planner (`src/batch_planner.py`)**: Validates Discovery Engine `v1` `ImportDocuments` limits (`100` docs `InlineSource`, `100` URI patterns / up to `1,000` matched files × `2 GiB` structured `GcsSource`, `100,000` files × decimal `200 MB` unstructured `GcsSource`, `128 GiB` per `BigQuerySource` table/partition), blocks `FULL` with `InlineSource`, blocks splitting `FULL` across batches or overlapping `FULL` and `INCREMENTAL` LROs on the same branch, and estimates indexing drain duration from your project's observed throughput.
2. **Safe Streaming `UpdateDocument` / `DeleteDocument` & Coalescer (`src/streaming_writer.py`)**: Uses public `v1` `UpdateDocument` (HTTP `PATCH`), guards against combining `allowMissing=true` with `updateMask` (which silently disables upsert and returns `NOT_FOUND` on missing docs), enforces top-level-only `updateMask` paths (`id`, `aclInfo`, `structData`, `jsonData`), and coalesces per-document bursts to `<= 1 QPS/doc` with bounded memory, monotonic clocks, version ordering, and ack-after-dispatch retry safety.
3. **Batch-vs-Streaming Watermark Reconciler (`src/streaming_writer.py`)**: Opens its capture window at/before warehouse snapshot export time, tracks both `UPSERT` and `DELETE` tombstones so bulk snapshots never overwrite newer edits or resurrect deleted docs, and replays safely without losing concurrent writes arriving mid-replay.
4. **Immutable Schema Reset Planner (`src/schema_migration.py`)**: Validates mandatory JSON Schema 2020-12 root keywords (`$schema` and `type: "object"`), distinguishes safe in-place scalar `integer -> number` widening from breaking type or array-depth changes, and builds the verified reset plan (`PurgeDocuments` → poll LRO to `done: true` → `DeleteSchema` → `CreateSchema` → `ImportDocuments` via GCS or BigQuery) that preserves `UserEvents` inside the same DataStore.

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```
