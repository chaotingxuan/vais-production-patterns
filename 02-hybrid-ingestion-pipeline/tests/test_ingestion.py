"""Unit tests for Part 2: Hybrid Batch + Streaming Ingestion for Google Cloud Agent Search."""

from __future__ import annotations

import pytest

from src.batch_planner import (
    DECIMAL_MB,
    GIB,
    BigQueryBatchSpec,
    GcsBatchSpec,
    ReconciliationMode,
    estimate_indexing_hours,
    validate_and_build_bq_import,
    validate_and_build_gcs_import,
    validate_and_build_inline_import,
)
from src.config import IngestionConfig
from src.schema_migration import (
    REQUIRED_JSON_SCHEMA_DRAFT,
    can_widen_in_place,
    plan_schema_type_change,
)
from src.streaming_writer import (
    BatchStreamingReconciler,
    PerDocumentWriteCoalescer,
    StreamingOp,
    build_delete_document_request,
    build_update_document_request,
)


def _valid_schema(prop_name: str, prop_type: str) -> dict:
    return {
        "$schema": REQUIRED_JSON_SCHEMA_DRAFT,
        "type": "object",
        "properties": {prop_name: {"type": prop_type}},
    }


def test_batch_planner_enforces_real_byte_file_limits_and_full_safety() -> None:
    # Structured GCS allows up to 1,000 matched files x 2 GiB (covering document/custom/csv/"")
    ok = validate_and_build_gcs_import(
        GcsBatchSpec(
            input_uris=["gs://demo-bucket/catalog-*.jsonl"],
            file_count=500,
            max_single_file_bytes=2 * GIB,
            total_bytes=1000 * GIB,
            data_schema="custom",
            reconciliation_mode=ReconciliationMode.INCREMENTAL,
        )
    )
    assert ok["reconciliationMode"] == "INCREMENTAL"
    assert ok["gcsSource"]["dataSchema"] == "custom"

    # Rejects > 1,000 matched structured files
    with pytest.raises(ValueError, match="1000 matched files"):
        validate_and_build_gcs_import(
            GcsBatchSpec(
                input_uris=["gs://demo-bucket/catalog-*.jsonl"],
                file_count=1001,
                max_single_file_bytes=1 * GIB,
                data_schema="document",
            )
        )

    # Unstructured GCS enforces decimal 200 MB (200,000,000 bytes), rejecting 200 MiB (209,715,200)
    with pytest.raises(ValueError, match="200,000,000 bytes"):
        validate_and_build_gcs_import(
            GcsBatchSpec(
                input_uris=["gs://demo-bucket/pdfs/*.pdf"],
                file_count=10,
                max_single_file_bytes=200 * 1024 * 1024,  # 200 MiB > 200 MB decimal
                data_schema="content",
            )
        )
    ok_unstructured = validate_and_build_gcs_import(
        GcsBatchSpec(
            input_uris=["gs://demo-bucket/pdfs/*.pdf"],
            file_count=10,
            max_single_file_bytes=200 * DECIMAL_MB,
            data_schema="content",
        )
    )
    assert ok_unstructured["gcsSource"]["dataSchema"] == "content"

    # Rejects splitting a FULL import across multiple batches
    with pytest.raises(ValueError, match="Never partition a FULL"):
        validate_and_build_gcs_import(
            GcsBatchSpec(
                input_uris=["gs://demo-bucket/part1.jsonl"],
                file_count=1,
                max_single_file_bytes=1 * GIB,
                reconciliation_mode=ReconciliationMode.FULL,
                batch_partition_count=2,
            )
        )

    # Rejects INCREMENTAL while a FULL LRO is already active on the same branch
    with pytest.raises(ValueError, match="while a FULL"):
        validate_and_build_gcs_import(
            GcsBatchSpec(
                input_uris=["gs://demo-bucket/delta.jsonl"],
                file_count=1,
                max_single_file_bytes=1024,
                reconciliation_mode=ReconciliationMode.INCREMENTAL,
                active_full_import_on_branch=True,
            )
        )

    # BigQuery with partitionDate and idField requires data_schema='custom'
    bq_ok = validate_and_build_bq_import(
        BigQueryBatchSpec(
            project_id="demo-proj",
            dataset_id="catalog",
            table_id="items",
            table_bytes=10 * GIB,
            data_schema="custom",
            partition_date={"year": 2026, "month": 12, "day": 30},
            id_field="doc_id",
        )
    )
    assert bq_ok["bigquerySource"]["partitionDate"] == {"year": 2026, "month": 12, "day": 30}
    assert bq_ok["idField"] == "doc_id"

    # Rejects idField on data_schema='document' (INVALID_ARGUMENT on Discovery Engine v1)
    with pytest.raises(ValueError, match="data_schema='custom'"):
        validate_and_build_bq_import(
            BigQueryBatchSpec(
                project_id="demo-proj",
                dataset_id="catalog",
                table_id="items",
                table_bytes=10 * GIB,
                data_schema="document",
                id_field="doc_id",
            )
        )

    # Rejects BigQuery table over 128 GiB and rejects negative sizes
    with pytest.raises(ValueError, match="128 GiB"):
        validate_and_build_bq_import(
            BigQueryBatchSpec(
                project_id="demo-proj",
                dataset_id="catalog",
                table_id="items_huge",
                table_bytes=140 * GIB,
            )
        )
    with pytest.raises(ValueError, match="non-negative"):
        validate_and_build_bq_import(
            BigQueryBatchSpec(
                project_id="demo-proj",
                dataset_id="catalog",
                table_id="items_bad",
                table_bytes=-1,
            )
        )

    # Rejects InlineSource with FULL mode
    with pytest.raises(ValueError, match="InlineSource"):
        validate_and_build_inline_import([{"id": "1"}], reconciliation_mode=ReconciliationMode.FULL)

    assert estimate_indexing_hours(1_000_000, estimated_indexing_qps=200.0) == 1.39


def test_update_document_enforces_allow_missing_and_top_level_update_mask() -> None:
    cfg = IngestionConfig(project_id="demo-project")

    # Full upsert with allowMissing=true (no updateMask)
    req = build_update_document_request(
        document_url=cfg.document_url("doc-42"),
        document_body={"id": "doc-42", "structData": {"title": "Updated Title"}},
        allow_missing=True,
    )
    assert req["method"] == "PATCH"
    assert req["params"] == {"allowMissing": "true"}

    # Valid top-level container patch with allowMissing=false
    acl_patch = build_update_document_request(
        document_url=cfg.document_url("doc-42"),
        document_body={"id": "doc-42", "aclInfo": {"readers": []}},
        allow_missing=False,
        update_mask=["aclInfo"],
    )
    assert acl_patch["params"] == {"allowMissing": "false", "updateMask": "aclInfo"}

    # Rejects nested sub-path like structData.title (fails INVALID_ARGUMENT on v1)
    with pytest.raises(ValueError, match="top-level Document fields"):
        build_update_document_request(
            document_url=cfg.document_url("doc-42"),
            document_body={"id": "doc-42", "structData": {"title": "Updated"}},
            allow_missing=False,
            update_mask=["structData.title"],
        )

    # Rejects combining allowMissing=true with a valid top-level updateMask (silent NOT_FOUND trap)
    with pytest.raises(ValueError, match="silently ignores"):
        build_update_document_request(
            document_url=cfg.document_url("doc-42"),
            document_body={"id": "doc-42", "structData": {"title": "Updated"}},
            allow_missing=True,
            update_mask=["structData"],
        )

    del_req = build_delete_document_request(document_url=cfg.document_url("doc-42"))
    assert del_req["method"] == "DELETE"


@pytest.mark.asyncio
async def test_per_document_coalescer_monotonic_ack_and_eviction() -> None:
    coalescer = PerDocumentWriteCoalescer(
        min_interval_seconds=1.05,
        eviction_ttl_seconds=10.0,
        max_tracked_docs=100,
    )

    # First write dispatches immediately
    first = coalescer.submit("doc-1", {"version": 1}, now_monotonic=100.0, source_version=1)
    assert first == {"version": 1}

    # Rapid ticks coalesce to highest source_version (out-of-order v2 ignored after v3)
    assert coalescer.submit("doc-1", {"version": 3}, now_monotonic=100.2, source_version=3) is None
    assert coalescer.submit("doc-1", {"version": 2}, now_monotonic=100.6, source_version=2) is None
    assert coalescer.poll_ready(now_monotonic=100.9) == []

    # Transient failure does NOT drop the pending payload
    async def flaky_send(doc_id: str, payload: dict) -> None:
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    with pytest.raises(RuntimeError, match="429"):
        await coalescer.dispatch_ready(flaky_send, now_monotonic=101.2)
    assert coalescer.poll_ready(now_monotonic=101.2) == [("doc-1", {"version": 3})]

    # Succeeding dispatch removes pending entry and records last_sent_version=3
    dispatched: list[tuple[str, dict]] = []

    async def ok_send(doc_id: str, payload: dict) -> None:
        dispatched.append((doc_id, payload))

    sent = await coalescer.dispatch_ready(ok_send, now_monotonic=101.3)
    assert sent == ["doc-1"]
    assert dispatched == [("doc-1", {"version": 3})]

    # Late out-of-order v2 arriving AFTER v3 was dispatched is rejected!
    assert coalescer.submit("doc-1", {"version": 2}, now_monotonic=103.0, source_version=2) is None
    assert coalescer.poll_ready(now_monotonic=105.0) == []

    # Idle doc timestamps are evicted past eviction_ttl_seconds
    coalescer.submit("doc-2", {"version": 1}, now_monotonic=120.0)
    assert "doc-1" not in coalescer._last_sent_at


@pytest.mark.asyncio
async def test_batch_streaming_reconciler_replays_upserts_and_delete_tombstones() -> None:
    rec = BatchStreamingReconciler()
    rec.begin_bulk_window(snapshot_epoch=1_000.0)

    assert rec.record_streaming_write("doc-old", {"v": 1}, event_epoch=999.0) is False
    assert rec.record_streaming_write("doc-hot", {"v": 2}, event_epoch=1_010.0) is True
    assert rec.record_streaming_write("doc-hot", {"v": 3}, event_epoch=1_050.0) is True
    assert rec.record_streaming_write("doc-takedown", {"v": 1}, event_epoch=1_020.0) is True
    assert rec.record_streaming_delete("doc-takedown", event_epoch=1_060.0) is True

    replayed_upserts: list[tuple[str, dict]] = []
    replayed_deletes: list[str] = []

    async def fake_upsert(doc_id: str, doc: dict) -> None:
        replayed_upserts.append((doc_id, doc))
        # Simulate a SAME-EPOCH edit arriving mid-replay (seq guard preserves it!)
        if doc_id == "doc-hot" and doc == {"v": 3}:
            rec.record_streaming_write("doc-hot", {"v": 4}, event_epoch=1_050.0)

    async def fake_delete(doc_id: str) -> None:
        replayed_deletes.append(doc_id)

    ops = await rec.replay_after_bulk(fake_upsert, fake_delete, drain_all=False)
    assert ops == [("doc-hot", StreamingOp.UPSERT), ("doc-takedown", StreamingOp.DELETE)]
    assert rec.has_pending is True
    assert rec.window_open is True

    # Follow-up drain replays same-epoch v4 and closes window cleanly
    ops2 = await rec.replay_after_bulk(fake_upsert, fake_delete, drain_all=True)
    assert ops2 == [("doc-hot", StreamingOp.UPSERT)]
    assert replayed_upserts[-1] == ("doc-hot", {"v": 4})
    assert rec.has_pending is False
    assert rec.window_open is False


def test_schema_migration_planner_validates_root_array_depth_and_purge_lro_barrier() -> None:
    cfg = IngestionConfig(project_id="demo-project", datastore_id="media-ds")
    assert can_widen_in_place("integer", "number") is True
    assert can_widen_in_place("integer", "number", old_is_array=False, new_is_array=True) is False
    assert can_widen_in_place("string", "integer") is False

    # Rejects schemas missing $schema OR using an older JSON Schema draft (e.g., draft-07)
    for bad_schema in [
        {"type": "object", "properties": {"duration_seconds": {"type": "number"}}},
        {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {"duration_seconds": {"type": "number"}},
        },
    ]:
        with pytest.raises(ValueError, match="2020-12"):
            plan_schema_type_change(
                cfg,
                field_name="duration_seconds",
                old_type="integer",
                new_type="number",
                new_schema=bad_schema,
            )

    # Rejects invalid non-gs:// reimport URIs
    with pytest.raises(ValueError, match="gs://"):
        plan_schema_type_change(
            cfg,
            field_name="duration_seconds",
            old_type="string",
            new_type="integer",
            new_schema=_valid_schema("duration_seconds", "integer"),
            reimport_gcs_uris=["https://example.com/catalog.jsonl"],
        )

    plan_ok = plan_schema_type_change(
        cfg,
        field_name="duration_seconds",
        old_type="integer",
        new_type="number",
        new_schema=_valid_schema("duration_seconds", "number"),
    )
    assert plan_ok.can_update_in_place is True
    assert [s["action"] for s in plan_ok.steps] == ["UpdateSchema"]

    plan_reset = plan_schema_type_change(
        cfg,
        field_name="duration_seconds",
        old_type="string",
        new_type="integer",
        new_schema=_valid_schema("duration_seconds", "integer"),
        reimport_gcs_uris=["gs://bucket/catalog.jsonl"],
    )
    assert plan_reset.can_update_in_place is False
    assert [s["action"] for s in plan_reset.steps] == [
        "PurgeDocuments",
        "PollPurgeDocumentsLRO",
        "DeleteSchema",
        "CreateSchema",
        "ImportDocuments",
    ]

    plan_bq = plan_schema_type_change(
        cfg,
        field_name="duration_seconds",
        old_type="string",
        new_type="integer",
        new_schema=_valid_schema("duration_seconds", "integer"),
        reimport_bq_spec=BigQueryBatchSpec(
            project_id="demo-project",
            dataset_id="catalog",
            table_id="items",
            table_bytes=5 * GIB,
        ),
    )
    assert "bigquerySource" in plan_bq.steps[-1]["body"]
