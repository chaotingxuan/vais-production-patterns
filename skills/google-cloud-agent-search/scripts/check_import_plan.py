#!/usr/bin/env python3
"""Standalone Discovery Engine v1 Ingestion & Schema-Reset Plan Validator CLI.

Zero third-party dependencies (Python 3.10+ stdlib only), zero network calls.

Supported JSON plan schemas (field `"operation"`):
  1. "import_bigquery":
       {"operation": "import_bigquery", "table_size_bytes": <int>, "data_schema": ""|"document"|"custom",
        "id_field": <str|null>, "auto_generate_ids": <bool>, "reconciliation_mode": "INCREMENTAL"|"FULL",
        "active_import_lros": <int>, "active_full_lro": <bool>}
  2. "import_gcs":
       {"operation": "import_gcs", "gcs_uris": ["gs://..."], "data_schema": ""|"document"|"custom"|"csv"|"avro"|"firestore_export"|"content"|"content-with-faq-csv",
        "matched_file_count": <int>, "max_file_bytes": <int>, "is_plain_text": <bool>,
        "id_field": <str|null>, "auto_generate_ids": <bool>, "reconciliation_mode": "INCREMENTAL"|"FULL",
        "active_import_lros": <int>, "active_full_lro": <bool>}
  3. "import_inline":
       {"operation": "import_inline", "document_count": <int>, "reconciliation_mode": "INCREMENTAL",
        "id_field": <str|null>, "auto_generate_ids": <bool>}
  4. "update_document":
       {"operation": "update_document", "allow_missing": <bool>, "update_mask": ["structData", "aclInfo"]}
  5. "schema_reset":
       {"operation": "schema_reset", "new_schema": {...}, "poll_purge_lro": true,
        "reimport_gcs_uris": ["gs://..."] XOR "reimport_bigquery_source": {"project_id": ..., "dataset_id": ..., "table_id": ..., "table_size_bytes": ...}}

Usage:
  python3 scripts/check_import_plan.py plan.json
  python3 scripts/check_import_plan.py plan.json --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

GIB = 1024 ** 3
DECIMAL_MB = 1_000_000
MAX_INLINE_DOCS = 100
MAX_GCS_URI_PATTERNS = 100
MAX_GCS_STRUCTURED_FILES = 1_000
MAX_GCS_STRUCTURED_FILE_BYTES = 2 * GIB
MAX_GCS_UNSTRUCTURED_FILES = 100_000
MAX_GCS_UNSTRUCTURED_FILE_BYTES = 200 * DECIMAL_MB
MAX_PLAIN_TEXT_BYTES = int(2.5 * DECIMAL_MB)
MAX_BQ_TABLE_BYTES = 128 * GIB

ALLOWED_BQ_SCHEMAS = frozenset({"", "document", "custom"})
ALLOWED_GCS_STRUCTURED_SCHEMAS = frozenset({"", "document", "custom", "csv", "avro", "firestore_export"})
ALLOWED_GCS_UNSTRUCTURED_SCHEMAS = frozenset({"content", "content-with-faq-csv"})
BQ_CUSTOM_ID_SCHEMAS = frozenset({"custom"})
GCS_CUSTOM_ID_SCHEMAS = frozenset({"avro", "content-with-faq-csv", "csv", "custom"})

# Verified top-level Document fields accepted by UpdateDocument update_mask (REST camelCase + proto snake_case).
ALLOWED_TOP_LEVEL_UPDATE_MASK = frozenset(
    {"id", "aclInfo", "structData", "jsonData", "acl_info", "struct_data", "json_data"}
)
REQUIRED_JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"


@dataclass
class PlanValidationReport:
    operation: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _parse_int(value: Any, name: str, errors: list[str], *, default: int | None = None) -> int | None:
    if value is None:
        if default is not None:
            return default
        errors.append(f"'{name}' must be an integer, got null.")
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        errors.append(f"'{name}' must be an integer, got {type(value).__name__}.")
        return None
    return value


def _check_reconciliation_lros(
    mode: str,
    *,
    active_import_lros: int,
    active_full_lro: bool,
    errors: list[str],
) -> None:
    if mode not in {"INCREMENTAL", "FULL"}:
        errors.append(f"reconciliation_mode must be 'INCREMENTAL' or 'FULL', got '{mode}'.")
        return
    if mode == "FULL" and (active_import_lros > 0 or active_full_lro):
        errors.append(
            "FULL ImportDocuments fails with FAILED_PRECONDITION while any other import LRO "
            f"is running on the same branch (active_import_lros={active_import_lros}, "
            f"active_full_lro={active_full_lro})."
        )
    if mode == "INCREMENTAL" and active_full_lro:
        errors.append(
            "INCREMENTAL ImportDocuments fails with FAILED_PRECONDITION while a FULL import LRO "
            "is running on the same branch."
        )


def _check_custom_id_options(
    source_label: str,
    data_schema: str,
    plan: dict[str, Any],
    allowed_schemas: frozenset[str],
    errors: list[str],
) -> None:
    has_id_field = bool(plan.get("id_field"))
    auto_gen = bool(plan.get("auto_generate_ids", False))
    if has_id_field and auto_gen:
        errors.append(f"{source_label}: Cannot set both id_field and auto_generate_ids=true.")
    if (has_id_field or auto_gen) and data_schema not in allowed_schemas:
        errors.append(
            f"{source_label}: id_field/auto_generate_ids are only valid for schemas in "
            f"{sorted(allowed_schemas)} (got data_schema='{data_schema}')."
        )


def _validate_gcs_uris(uris: Any, errors: list[str]) -> None:
    if not isinstance(uris, list) or not uris:
        errors.append("gcs_uris must be a non-empty list of 1..100 'gs://' URI patterns.")
        return
    if len(uris) > MAX_GCS_URI_PATTERNS:
        errors.append(f"gcs_uris count ({len(uris)}) exceeds the {MAX_GCS_URI_PATTERNS} URI pattern limit.")
    for u in uris:
        if not isinstance(u, str) or not u.startswith("gs://") or len(u) <= 5:
            errors.append(f"Invalid GCS URI '{u}'; must start with 'gs://'.")


def validate_plan(plan: dict[str, Any]) -> PlanValidationReport:
    op = str(plan.get("operation") or "").strip()
    errors: list[str] = []
    warnings: list[str] = []

    if op == "import_bigquery":
        mode = str(plan.get("reconciliation_mode") or "INCREMENTAL").upper()
        active_lros = _parse_int(plan.get("active_import_lros"), "active_import_lros", errors, default=0)
        if active_lros is not None:
            if active_lros < 0:
                errors.append("active_import_lros must be >= 0.")
            else:
                _check_reconciliation_lros(
                    mode,
                    active_import_lros=active_lros,
                    active_full_lro=bool(plan.get("active_full_lro", False)),
                    errors=errors,
                )
        size_bytes = _parse_int(plan.get("table_size_bytes"), "table_size_bytes", errors)
        if size_bytes is not None:
            if size_bytes <= 0:
                errors.append("table_size_bytes must be > 0.")
            elif size_bytes > MAX_BQ_TABLE_BYTES:
                errors.append(
                    f"BigQuerySource size ({size_bytes} bytes) exceeds 128 GiB ({MAX_BQ_TABLE_BYTES} bytes)."
                )
        raw_schema = plan.get("data_schema", "")
        data_schema = "" if raw_schema is None else str(raw_schema)
        if data_schema not in ALLOWED_BQ_SCHEMAS:
            errors.append(
                f"BigQuerySource data_schema '{data_schema}' is invalid; expected one of {sorted(ALLOWED_BQ_SCHEMAS)}."
            )
        _check_custom_id_options("BigQuerySource", data_schema, plan, BQ_CUSTOM_ID_SCHEMAS, errors)
        if mode == "FULL":
            warnings.append(
                "FULL mode sweeps documents missing from this snapshot; never split a FULL import "
                "across multiple sequential batches, and start CDC watermark capture at export start."
            )

    elif op == "import_gcs":
        mode = str(plan.get("reconciliation_mode") or "INCREMENTAL").upper()
        active_lros = _parse_int(plan.get("active_import_lros"), "active_import_lros", errors, default=0)
        if active_lros is not None:
            if active_lros < 0:
                errors.append("active_import_lros must be >= 0.")
            else:
                _check_reconciliation_lros(
                    mode,
                    active_import_lros=active_lros,
                    active_full_lro=bool(plan.get("active_full_lro", False)),
                    errors=errors,
                )
        _validate_gcs_uris(plan.get("gcs_uris"), errors)
        raw_schema = plan.get("data_schema", "")
        data_schema = "" if raw_schema is None else str(raw_schema)
        matched_files = _parse_int(plan.get("matched_file_count"), "matched_file_count", errors, default=1)
        max_file_bytes = _parse_int(plan.get("max_file_bytes"), "max_file_bytes", errors, default=1)
        if matched_files is not None and matched_files <= 0:
            errors.append("matched_file_count must be > 0.")
        if max_file_bytes is not None and max_file_bytes <= 0:
            errors.append("max_file_bytes must be > 0.")

        if data_schema in ALLOWED_GCS_UNSTRUCTURED_SCHEMAS:
            if matched_files is not None and matched_files > MAX_GCS_UNSTRUCTURED_FILES:
                errors.append(
                    f"Unstructured GcsSource matched_file_count ({matched_files}) exceeds {MAX_GCS_UNSTRUCTURED_FILES}."
                )
            if max_file_bytes is not None and max_file_bytes > MAX_GCS_UNSTRUCTURED_FILE_BYTES:
                errors.append(
                    f"Unstructured GcsSource max_file_bytes ({max_file_bytes}) exceeds decimal 200 MB "
                    f"({MAX_GCS_UNSTRUCTURED_FILE_BYTES} bytes)."
                )
            if plan.get("is_plain_text") and max_file_bytes is not None and max_file_bytes > MAX_PLAIN_TEXT_BYTES:
                warnings.append(
                    f"Plain-text file ({max_file_bytes} bytes) exceeds 2.5 MB ({MAX_PLAIN_TEXT_BYTES} bytes) "
                    "and will be truncated at index time."
                )
        elif data_schema in ALLOWED_GCS_STRUCTURED_SCHEMAS:
            if data_schema == "firestore_export":
                warnings.append(
                    "firestore_export uses dedicated backend count/size limits; verify against current Cloud Quotas."
                )
            else:
                if matched_files is not None and matched_files > MAX_GCS_STRUCTURED_FILES:
                    errors.append(
                        f"Structured GcsSource matched_file_count ({matched_files}) exceeds {MAX_GCS_STRUCTURED_FILES}."
                    )
                if max_file_bytes is not None and max_file_bytes > MAX_GCS_STRUCTURED_FILE_BYTES:
                    errors.append(
                        f"Structured GcsSource max_file_bytes ({max_file_bytes}) exceeds 2 GiB "
                        f"({MAX_GCS_STRUCTURED_FILE_BYTES} bytes)."
                    )
        else:
            all_gcs = sorted(ALLOWED_GCS_STRUCTURED_SCHEMAS | ALLOWED_GCS_UNSTRUCTURED_SCHEMAS)
            errors.append(f"Unknown GcsSource data_schema '{data_schema}'; expected one of {all_gcs}.")

        _check_custom_id_options("GcsSource", data_schema, plan, GCS_CUSTOM_ID_SCHEMAS, errors)
        if mode == "FULL":
            warnings.append(
                "FULL mode sweeps documents missing from this snapshot; never split a FULL import "
                "across multiple sequential batches, and start CDC watermark capture at export start."
            )

    elif op == "import_inline":
        mode = str(plan.get("reconciliation_mode") or "INCREMENTAL").upper()
        if mode not in {"INCREMENTAL", "FULL"}:
            errors.append(f"reconciliation_mode must be 'INCREMENTAL' (got '{mode}').")
        elif mode == "FULL":
            errors.append("InlineSource does not support FULL reconciliation (INVALID_ARGUMENT).")
        if plan.get("id_field") or plan.get("auto_generate_ids"):
            errors.append("InlineSource does not support id_field or auto_generate_ids=true.")
        doc_count = _parse_int(plan.get("document_count"), "document_count", errors)
        if doc_count is not None and (doc_count <= 0 or doc_count > MAX_INLINE_DOCS):
            errors.append(f"InlineSource document_count ({doc_count}) must be between 1 and {MAX_INLINE_DOCS}.")

    elif op == "update_document":
        allow_missing = bool(plan.get("allow_missing", False))
        update_mask = plan.get("update_mask")
        if update_mask is None:
            update_mask = []
        if not isinstance(update_mask, list):
            errors.append("update_mask must be a list of top-level Document field names.")
        else:
            if allow_missing and len(update_mask) > 0:
                errors.append(
                    "allow_missing=true combined with update_mask silently disables upsert and returns "
                    "NOT_FOUND for missing documents; omit update_mask for full upserts or set allow_missing=false."
                )
            for path in update_mask:
                if not isinstance(path, str) or "." in path or path not in ALLOWED_TOP_LEVEL_UPDATE_MASK:
                    errors.append(
                        f"Invalid update_mask path '{path}'; Discovery Engine v1 allows only "
                        "top-level Document fields: id, aclInfo, structData, jsonData "
                        "(or proto snake_case acl_info, struct_data, json_data)."
                    )

    elif op == "schema_reset":
        new_schema = plan.get("new_schema")
        if not isinstance(new_schema, dict):
            errors.append("schema_reset requires 'new_schema' JSON Schema object.")
        else:
            if new_schema.get("$schema") != REQUIRED_JSON_SCHEMA_DRAFT:
                errors.append(
                    f"new_schema.$schema must be '{REQUIRED_JSON_SCHEMA_DRAFT}', got '{new_schema.get('$schema')}'."
                )
            if new_schema.get("type") != "object":
                errors.append("new_schema.type must be 'object'.")
        has_gcs = "reimport_gcs_uris" in plan and plan["reimport_gcs_uris"] is not None
        has_bq = "reimport_bigquery_source" in plan and plan["reimport_bigquery_source"] is not None
        if has_gcs == has_bq:
            errors.append(
                "schema_reset must specify exactly one of 'reimport_gcs_uris' or 'reimport_bigquery_source'."
            )
        elif has_gcs:
            _validate_gcs_uris(plan["reimport_gcs_uris"], errors)
        else:
            bq = plan["reimport_bigquery_source"]
            if not isinstance(bq, dict):
                errors.append("reimport_bigquery_source must be a JSON object.")
            else:
                for req_k in ("project_id", "dataset_id", "table_id"):
                    val = bq.get(req_k)
                    if not isinstance(val, str) or not val.strip():
                        errors.append(f"reimport_bigquery_source.{req_k} must be a non-empty string.")
                if "table_size_bytes" in bq:
                    bq_size = _parse_int(bq.get("table_size_bytes"), "reimport_bigquery_source.table_size_bytes", errors)
                    if bq_size is not None:
                        if bq_size <= 0:
                            errors.append("reimport_bigquery_source.table_size_bytes must be > 0.")
                        elif bq_size > MAX_BQ_TABLE_BYTES:
                            errors.append(
                                f"reimport_bigquery_source.table_size_bytes ({bq_size}) exceeds 128 GiB."
                            )
                bq_schema = "" if bq.get("data_schema") is None else str(bq.get("data_schema"))
                if bq_schema not in ALLOWED_BQ_SCHEMAS:
                    errors.append(
                        f"reimport_bigquery_source.data_schema '{bq_schema}' must be one of {sorted(ALLOWED_BQ_SCHEMAS)}."
                    )
                _check_custom_id_options("reimport_bigquery_source", bq_schema, bq, BQ_CUSTOM_ID_SCHEMAS, errors)
        if not plan.get("poll_purge_lro", True):
            errors.append(
                "Polling the PurgeDocuments LRO to done=true before DeleteSchema is mandatory "
                "(otherwise DeleteSchema fails with FAILED_PRECONDITION)."
            )
        warnings.append(
            "Reminder: DeleteSchema and CreateSchema both return LROs, and search returns zero "
            "results between PurgeDocuments and re-import completion (UserEvents are preserved)."
        )

    else:
        errors.append(
            f"Unsupported operation '{op}'. Expected one of: "
            "import_bigquery, import_gcs, import_inline, update_document, schema_reset."
        )

    return PlanValidationReport(operation=op or "unknown", errors=errors, warnings=warnings)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Validate a Google Cloud Agent Search ingestion or schema-reset plan.",
        epilog=(
            "Expected JSON input requires an 'operation' key: "
            "import_bigquery | import_gcs | import_inline | update_document | schema_reset.\n"
            "See references/02-hybrid-ingestion.md for full field schemas."
        ),
    )
    parser.add_argument("plan_path", help="Path to JSON plan file (or '-' for stdin).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    try:
        raw_text = sys.stdin.read() if args.plan_path == "-" else Path(args.plan_path).read_text(encoding="utf-8")
        plan = json.loads(raw_text)
        if not isinstance(plan, dict):
            raise ValueError("Plan root must be a JSON object.")
    except Exception as exc:
        print(f"ERROR: Could not read plan JSON: {exc}", file=sys.stderr)
        return 2

    report = validate_plan(plan)
    if args.as_json:
        out = asdict(report)
        out["ok"] = report.ok
        print(json.dumps(out, indent=2))
    else:
        print(f"Ingestion Plan Validation ({report.operation}): {'PASS' if report.ok else 'FAIL'}")
        for err in report.errors:
            print(f"  [ERROR] {err}")
        for warn in report.warnings:
            print(f"  [WARN]  {warn}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
