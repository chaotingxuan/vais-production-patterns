"""5-Step Immutable Schema Migration Planner preserving UserEvents.

Verified Discovery Engine v1 behavior:
  - `UpdateSchema` allows adding new fields and toggling annotations, while restricting
    type changes on existing fields to scalar `integer -> number` widening (array-depth
    changes like scalar <-> array and all other type changes or field removals fail).
  - Deleting & recreating the DataStore breaks the `document_id` join key for
    downstream catalog-keyed `UserEvents` training (personalization & click-based reranking).
  - Instead, run the verified 5-step in-place DataStore reset:
      1. Pause streaming ingestion and call `PurgeDocuments(filter="*", force=true)`.
      2. Poll the `PurgeDocuments` LRO until `done: true` (mandatory barrier; calling
         `DeleteSchema` before Purge finishes fails with `FAILED_PRECONDITION`).
      3. `DeleteSchema(name=".../schemas/default_schema")` (returns an LRO — wait until
         done; soft-deleted rows do NOT block it).
      4. `CreateSchema(schemaId="default_schema")` (returns an LRO — wait until done)
         with exact JSON Schema 2020-12 `$schema` + `"type": "object"`.
      5. `ImportDocuments` (GCS or BigQuery) to repopulate the catalog.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .batch_planner import MAX_GCS_URI_PATTERNS, BigQueryBatchSpec, validate_and_build_bq_import
from .config import IngestionConfig

REQUIRED_JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"


@dataclass(frozen=True)
class SchemaMigrationPlan:
    can_update_in_place: bool
    reason: str
    preserves_user_events: bool
    requires_streaming_pause: bool
    steps: list[dict[str, Any]]


def validate_json_schema_root(schema: dict[str, Any]) -> None:
    """Validate mandatory Discovery Engine v1 JSON Schema 2020-12 root keywords."""
    if not isinstance(schema, dict):
        raise ValueError("Schema must be a JSON object.")
    schema_uri = schema.get("$schema")
    if schema_uri != REQUIRED_JSON_SCHEMA_DRAFT:
        raise ValueError(
            f"JSON Schema root '$schema' must be exactly '{REQUIRED_JSON_SCHEMA_DRAFT}' "
            f"(got {schema_uri!r}); older drafts or omitted '$schema' fail Discovery Engine v1 with HTTP 400."
        )
    if schema.get("type") != "object":
        raise ValueError(
            "JSON Schema root must include '\"type\": \"object\"'; omitting it fails "
            "Discovery Engine v1 schema validation with HTTP 400."
        )


def _validate_gcs_uris(uris: list[str]) -> list[str]:
    if not uris or len(uris) > MAX_GCS_URI_PATTERNS:
        raise ValueError(
            f"reimport_gcs_uris must contain 1..{MAX_GCS_URI_PATTERNS} valid gs:// URI pattern(s)."
        )
    cleaned: list[str] = []
    for uri in uris:
        u = uri.strip() if isinstance(uri, str) else ""
        if not u.startswith("gs://") or len(u) <= len("gs://"):
            raise ValueError(f"Invalid GCS URI {uri!r}; must start with 'gs://'.")
        cleaned.append(u)
    return cleaned


def can_widen_in_place(
    old_type: str,
    new_type: str,
    *,
    old_is_array: bool = False,
    new_is_array: bool = False,
) -> bool:
    """Return True iff Discovery Engine v1 `UpdateSchema` permits the existing-field type change.

    Note: `UpdateSchema` also permits adding new fields and toggling annotations, but for
    an existing field's type it rejects array-depth changes (scalar <-> array) and permits
    only `integer -> number` widening.
    """
    if old_is_array != new_is_array:
        return False
    o = old_type.strip().lower()
    n = new_type.strip().lower()
    return o == n or (o == "integer" and n == "number")


def plan_schema_type_change(
    config: IngestionConfig,
    *,
    field_name: str,
    old_type: str,
    new_type: str,
    new_schema: dict[str, Any],
    reimport_gcs_uris: list[str] | None = None,
    reimport_bq_spec: BigQueryBatchSpec | None = None,
    old_is_array: bool = False,
    new_is_array: bool = False,
) -> SchemaMigrationPlan:
    """Generate either an in-place `UpdateSchema` or the verified 5-step DataStore reset plan."""
    validate_json_schema_root(new_schema)

    if can_widen_in_place(
        old_type,
        new_type,
        old_is_array=old_is_array,
        new_is_array=new_is_array,
    ):
        return SchemaMigrationPlan(
            can_update_in_place=True,
            reason=f"'{field_name}' ({old_type} -> {new_type}) is permitted in-place by UpdateSchema.",
            preserves_user_events=True,
            requires_streaming_pause=False,
            steps=[
                {
                    "step": 1,
                    "action": "UpdateSchema",
                    "method": "PATCH",
                    "url": config.default_schema_url,
                    "body": {"structSchema": new_schema},
                }
            ],
        )

    if (reimport_gcs_uris is not None) == (reimport_bq_spec is not None):
        raise ValueError(
            "Provide exactly one re-import source for a destructive schema reset: "
            "either `reimport_gcs_uris` or `reimport_bq_spec`."
        )

    if reimport_bq_spec is not None:
        import_body = validate_and_build_bq_import(reimport_bq_spec)
    else:
        assert reimport_gcs_uris is not None
        validated_uris = _validate_gcs_uris(reimport_gcs_uris)
        import_body = {
            "gcsSource": {"inputUris": validated_uris, "dataSchema": "document"},
            "reconciliationMode": "INCREMENTAL",
        }

    return SchemaMigrationPlan(
        can_update_in_place=False,
        reason=(
            f"UpdateSchema rejects '{field_name}' ({old_type}, array={old_is_array} -> "
            f"{new_type}, array={new_is_array}); existing-field type changes only allow "
            "same-depth integer -> number widening. Running the 5-step in-place DataStore reset "
            "preserves the DataStore identity so UserEvents rejoin by document_id."
        ),
        preserves_user_events=True,
        requires_streaming_pause=True,
        steps=[
            {
                "step": 1,
                "action": "PurgeDocuments",
                "method": "POST",
                "url": config.purge_documents_url,
                "body": {"filter": "*", "force": True},
                "note": "Pause streaming writers first; returns an async LRO (can take hours on large catalogs).",
            },
            {
                "step": 2,
                "action": "PollPurgeDocumentsLRO",
                "method": "GET",
                "url": config.operation_url("<purge_operation_name>"),
                "body": None,
                "note": "Mandatory barrier: poll until done==true and error is absent; DeleteSchema fails FAILED_PRECONDITION if active rows remain.",
            },
            {
                "step": 3,
                "action": "DeleteSchema",
                "method": "DELETE",
                "url": config.default_schema_url,
                "body": None,
                "note": "Returns an LRO (poll to done==true before step 4). Checks active docs only (soft-deleted rows do not block). Writes fail FAILED_PRECONDITION until step 4 finishes.",
            },
            {
                "step": 4,
                "action": "CreateSchema",
                "method": "POST",
                "url": config.create_schema_url,
                "body": {"structSchema": new_schema},
                "note": "Returns an LRO (poll to done==true before step 5). Restores default_schema with JSON Schema 2020-12 root ($schema + type: object).",
            },
            {
                "step": 5,
                "action": "ImportDocuments",
                "method": "POST",
                "url": config.import_documents_url,
                "body": import_body,
                "note": "Repopulates catalog; historical DWH joined events keep their snapshot, unjoined events retry up to 15 days, and catalog-keyed training rejoins by document_id.",
            },
        ],
    )
