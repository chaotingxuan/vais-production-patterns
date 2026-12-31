"""Batch ImportDocuments planner & verified Discovery Engine v1 byte/file limit validator.

Enforces documented Discovery Engine v1 limits (replacing the myth of a 1M-5M doc cap):
  - InlineSource: max 100 documents; FULL reconciliation forbidden (INVALID_ARGUMENT).
  - GcsSource (structured: 'document', 'custom', 'csv', or ''): max 100 URI patterns,
    up to 1,000 matched files x 2 GiB per file.
  - GcsSource (unstructured: 'content'): max 100,000 files x 200 MB decimal (200,000,000 bytes;
    plain text truncates at 2.5 MB).
  - BigQuerySource: max 128 GiB per table or partition.
  - FULL reconciliation: runs in-place (non-atomic, progressive visibility), mutually
    exclusive with any other import LRO on the same branch (both FULL-blocks-INCREMENTAL
    and INCREMENTAL-blocks-FULL), and MUST NEVER be split across sequential batches.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

GIB = 1024**3
DECIMAL_MB = 1_000_000

MAX_INLINE_DOCS = 100
MAX_GCS_URI_PATTERNS = 100
MAX_GCS_STRUCTURED_FILES = 1_000
MAX_GCS_STRUCTURED_FILE_BYTES = 2 * GIB
MAX_GCS_UNSTRUCTURED_FILES = 100_000
MAX_GCS_UNSTRUCTURED_FILE_BYTES = 200 * DECIMAL_MB  # Decimal 200 MB (200,000,000 bytes)
MAX_BQ_TABLE_BYTES = 128 * GIB

STRUCTURED_DATA_SCHEMAS = frozenset({"document", "custom", "csv", ""})
UNSTRUCTURED_DATA_SCHEMAS = frozenset({"content"})


class ReconciliationMode(str, Enum):
    INCREMENTAL = "INCREMENTAL"
    FULL = "FULL"


@dataclass(frozen=True)
class GcsBatchSpec:
    input_uris: list[str]
    file_count: int
    max_single_file_bytes: int
    total_bytes: int = 0
    data_schema: str = "document"  # 'document', 'custom', 'csv', '' (structured) or 'content'
    reconciliation_mode: ReconciliationMode = ReconciliationMode.INCREMENTAL
    batch_partition_count: int = 1
    active_import_lros_on_branch: int = 0
    active_full_import_on_branch: bool = False


@dataclass(frozen=True)
class BigQueryBatchSpec:
    project_id: str
    dataset_id: str
    table_id: str
    table_bytes: int
    data_schema: str = "document"
    reconciliation_mode: ReconciliationMode = ReconciliationMode.INCREMENTAL
    batch_partition_count: int = 1
    active_import_lros_on_branch: int = 0
    active_full_import_on_branch: bool = False
    partition_date: dict[str, int] | None = None  # {"year": 2026, "month": 12, "day": 30}
    auto_generate_ids: bool = False
    id_field: str | None = None


def validate_and_build_gcs_import(spec: GcsBatchSpec) -> dict[str, Any]:
    """Validate GCS batch limits & FULL safety rules, returning an ImportDocuments payload."""
    if not spec.input_uris:
        raise ValueError("input_uris cannot be empty.")
    if len(spec.input_uris) > MAX_GCS_URI_PATTERNS:
        raise ValueError(f"GcsSource allows at most {MAX_GCS_URI_PATTERNS} URI patterns.")
    if spec.file_count <= 0:
        raise ValueError("file_count must be positive.")
    if spec.max_single_file_bytes < 0 or spec.total_bytes < 0:
        raise ValueError("Byte sizes must be non-negative.")

    schema_key = spec.data_schema.strip().lower()
    if schema_key not in STRUCTURED_DATA_SCHEMAS and schema_key not in UNSTRUCTURED_DATA_SCHEMAS:
        raise ValueError(
            f"Unsupported data_schema {spec.data_schema!r}. Expected one of "
            f"{sorted(STRUCTURED_DATA_SCHEMAS | UNSTRUCTURED_DATA_SCHEMAS)}."
        )

    _check_reconciliation_rules(
        spec.reconciliation_mode,
        spec.batch_partition_count,
        spec.active_import_lros_on_branch,
        spec.active_full_import_on_branch,
    )

    if schema_key in STRUCTURED_DATA_SCHEMAS:
        if spec.file_count > MAX_GCS_STRUCTURED_FILES:
            raise ValueError(
                f"Structured GcsSource allows at most {MAX_GCS_STRUCTURED_FILES} matched files "
                f"(got {spec.file_count})."
            )
        if spec.max_single_file_bytes > MAX_GCS_STRUCTURED_FILE_BYTES:
            raise ValueError("Structured GcsSource file size cannot exceed 2 GiB per file.")
    else:
        if spec.file_count > MAX_GCS_UNSTRUCTURED_FILES:
            raise ValueError(
                f"Unstructured GcsSource allows at most {MAX_GCS_UNSTRUCTURED_FILES} files."
            )
        if spec.max_single_file_bytes > MAX_GCS_UNSTRUCTURED_FILE_BYTES:
            raise ValueError(
                "Unstructured GcsSource file size cannot exceed 200 MB (200,000,000 bytes) per file."
            )

    gcs_source: dict[str, Any] = {"inputUris": list(spec.input_uris)}
    if spec.data_schema:
        gcs_source["dataSchema"] = spec.data_schema

    return {
        "gcsSource": gcs_source,
        "reconciliationMode": spec.reconciliation_mode.value,
    }


def validate_and_build_bq_import(spec: BigQueryBatchSpec) -> dict[str, Any]:
    """Validate BigQuery batch limits (128 GiB cap) & FULL safety rules."""
    if spec.table_bytes < 0:
        raise ValueError("table_bytes must be non-negative.")
    if spec.auto_generate_ids and spec.id_field:
        raise ValueError("Cannot specify both auto_generate_ids=True and id_field.")
    if (spec.auto_generate_ids or spec.id_field) and spec.data_schema.strip().lower() != "custom":
        raise ValueError(
            "BigQuerySource `autoGenerateIds` and `idField` are only valid when "
            "`data_schema='custom'` (rejected with INVALID_ARGUMENT on 'document' schema)."
        )
    _check_reconciliation_rules(
        spec.reconciliation_mode,
        spec.batch_partition_count,
        spec.active_import_lros_on_branch,
        spec.active_full_import_on_branch,
    )
    if spec.table_bytes > MAX_BQ_TABLE_BYTES:
        raise ValueError(
            f"BigQuerySource exceeds 128 GiB per table/partition limit "
            f"({spec.table_bytes / GIB:.1f} GiB). Export to GCS or split into INCREMENTAL partitions."
        )

    bq_source: dict[str, Any] = {
        "projectId": spec.project_id,
        "datasetId": spec.dataset_id,
        "tableId": spec.table_id,
    }
    if spec.data_schema:
        bq_source["dataSchema"] = spec.data_schema
    if spec.partition_date is not None:
        bq_source["partitionDate"] = dict(spec.partition_date)

    payload: dict[str, Any] = {
        "bigquerySource": bq_source,
        "reconciliationMode": spec.reconciliation_mode.value,
    }
    if spec.auto_generate_ids:
        payload["autoGenerateIds"] = True
    if spec.id_field:
        payload["idField"] = spec.id_field
    return payload


def validate_and_build_inline_import(
    documents: list[dict[str, Any]],
    *,
    reconciliation_mode: ReconciliationMode = ReconciliationMode.INCREMENTAL,
    active_full_import_on_branch: bool = False,
) -> dict[str, Any]:
    """Validate InlineSource (<= 100 docs, INCREMENTAL only)."""
    if reconciliation_mode == ReconciliationMode.FULL:
        raise ValueError("FULL reconciliation is forbidden with InlineSource (INVALID_ARGUMENT).")
    if active_full_import_on_branch:
        raise ValueError(
            "Cannot start an INCREMENTAL import while a FULL import LRO is running on the same branch "
            "(FAILED_PRECONDITION)."
        )
    if not documents or len(documents) > MAX_INLINE_DOCS:
        raise ValueError(f"InlineSource requires 1..{MAX_INLINE_DOCS} documents (got {len(documents)}).")
    return {
        "inlineSource": {"documents": documents},
        "reconciliationMode": reconciliation_mode.value,
    }


def estimate_indexing_hours(
    changed_or_deleted_docs: int,
    *,
    estimated_indexing_qps: float = 200.0,
) -> float:
    """Estimate indexing drain time given a catalog churn count and observed indexing QPS.

    Unchanged documents are skipped with zero re-indexing. Pass your project's
    empirically observed sustained indexing throughput (docs/sec) to plan batch windows.
    """
    if changed_or_deleted_docs < 0:
        raise ValueError("changed_or_deleted_docs must be non-negative.")
    if estimated_indexing_qps <= 0:
        raise ValueError("estimated_indexing_qps must be positive.")
    return round(changed_or_deleted_docs / (estimated_indexing_qps * 3600.0), 2)


def _check_reconciliation_rules(
    mode: ReconciliationMode,
    batch_partition_count: int,
    active_import_lros_on_branch: int,
    active_full_import_on_branch: bool,
) -> None:
    if batch_partition_count < 1:
        raise ValueError("batch_partition_count must be >= 1.")
    if active_import_lros_on_branch < 0:
        raise ValueError("active_import_lros_on_branch must be non-negative.")
    if active_full_import_on_branch:
        raise ValueError(
            "No import LRO (INCREMENTAL or FULL) may start while a FULL reconciliation LRO "
            "is already active on the same branch (FAILED_PRECONDITION)."
        )
    if mode == ReconciliationMode.FULL:
        if batch_partition_count > 1:
            raise ValueError(
                "Never partition a FULL reconciliation import across multiple batches: "
                "each batch deletes documents written by previous batches."
            )
        if active_import_lros_on_branch > 0:
            raise ValueError(
                "FULL reconciliation is mutually exclusive with any other running import LRO "
                "on the same branch (FAILED_PRECONDITION)."
            )
