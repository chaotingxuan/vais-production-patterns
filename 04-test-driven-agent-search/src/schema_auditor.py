"""Discovery Engine v1 Schema Auditor for Google Cloud Agent Search.

Enforces verified schema constraints before calling `schemas.patch` / `CreateSchema`:
  1. Validates mandatory JSON Schema 2020-12 root keywords (`$schema`, `type: "object"`).
  2. Rejects `weight`, `searchable`, and any explicit `indexable` key (even `false`)
     on `keyPropertyMapping` fields (top-level, nested, and primitive array `items`).
  3. Rejects `indexable`, `searchable`, `retrievable`, and `weight` on `type: "object"`
     parent nodes and on outer `type: "array"` nodes (with the verified exception of
     `keyPropertyMapping: "embedding_vector"` on array nodes).
  4. Warns when verbose fields (summaries/descriptions/bodies) use `weight: "high"` OR
     `weight: "very_high"` (single-concept pooling applies to both!).
  5. Enforces ALL verified Discovery Engine v1 schema quotas—including `derived_properties`:
       - 50 indexable leaves (default)
       - 50 searchable leaves
       - 50 retrievable leaves
       - 10 `prefixMatchable` leaves (separate cap)
       - 10 `partialMatchable` leaves (separate cap)
       - 3 `saytCompatible` leaves
       - 1,000 total schema nodes
  6. Cross-checks Part 3 <-> Part 4 coupling: any top-level numeric field used as
     `c.<field>` in `RANK_BY_FORMULA` must match `^[a-zA-Z][a-zA-Z0-9_]*$` and stay `retrievable=true`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

VALID_WEIGHTS = frozenset({"very_low", "low", "default", "high", "very_high"})
VERBOSE_FIELD_HINTS = ("summary", "description", "body", "abstract", "content", "transcript")
_ARRAY_FORBIDDEN_KEYS = ("indexable", "searchable", "retrievable", "weight")
_OBJECT_FORBIDDEN_KEYS = ("indexable", "searchable", "retrievable", "weight")
_CUSTOM_SIGNAL_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]*$")


@dataclass
class SchemaAuditReport:
    """Structured pre-flight validation result for a Discovery Engine v1 JSON Schema."""

    indexable_leaf_count: int
    searchable_leaf_count: int
    retrievable_leaf_count: int
    prefix_matchable_count: int
    partial_matchable_count: int
    sayt_compatible_count: int
    total_node_count: int
    very_high_fields: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def audit_schema(
    schema: dict[str, Any],
    *,
    formula_custom_fields: Iterable[str] = (),
    max_indexable_fields: int = 50,
    max_searchable_fields: int = 50,
    max_retrievable_fields: int = 50,
    max_prefix_matchable_fields: int = 10,
    max_partial_matchable_fields: int = 10,
    max_sayt_compatible_fields: int = 3,
    max_total_fields: int = 1000,
    require_root_keywords: bool = True,
) -> SchemaAuditReport:
    """Audit a Discovery Engine v1 JSON Schema against verified validation rules & quotas."""
    indexable = 0
    searchable = 0
    retrievable = 0
    prefix_matchable = 0
    partial_matchable = 0
    sayt_compatible = 0
    total_nodes = 0
    very_high: list[str] = []
    errors: list[str] = []
    warnings: list[str] = []

    if require_root_keywords:
        if not isinstance(schema.get("$schema"), str) or not schema["$schema"].strip():
            errors.append(
                "Root schema is missing '$schema' (e.g., 'https://json-schema.org/draft/2020-12/schema')."
            )
        if schema.get("type") != "object":
            errors.append("Root schema must specify '\"type\": \"object\"'.")

    top_level_props = schema.get("properties", {})
    derived_props = schema.get("derived_properties", {})

    def _audit_leaf(path: str, spec: dict[str, Any]) -> None:
        nonlocal indexable, searchable, retrievable, prefix_matchable, partial_matchable, sayt_compatible
        key_mapping = spec.get("keyPropertyMapping")
        weight = spec.get("weight")
        has_explicit_indexable = "indexable" in spec
        has_explicit_searchable = "searchable" in spec
        is_indexable = bool(spec.get("indexable", False))
        is_searchable = bool(spec.get("searchable", False))
        is_retrievable = bool(spec.get("retrievable", False))

        if key_mapping:
            if has_explicit_indexable:
                errors.append(
                    f"{path}: keyPropertyMapping='{key_mapping}' fields must not set 'indexable' "
                    "(even indexable=false is rejected with INVALID_ARGUMENT)."
                )
            if has_explicit_searchable:
                errors.append(
                    f"{path}: keyPropertyMapping='{key_mapping}' fields must not set 'searchable' "
                    "(INVALID_ARGUMENT)."
                )
            if weight is not None:
                errors.append(
                    f"{path}: Key property '{key_mapping}' must not contain a 'weight' annotation "
                    "(INVALID_ARGUMENT). Title receives dedicated title-region weighting automatically."
                )
        else:
            if is_indexable:
                indexable += 1
            if is_searchable:
                searchable += 1
            if weight is not None:
                _validate_weight(path, spec, weight, very_high, errors, warnings)

        if is_retrievable:
            retrievable += 1
        if spec.get("prefixMatchable"):
            prefix_matchable += 1
        if spec.get("partialMatchable"):
            partial_matchable += 1
        if spec.get("saytCompatible"):
            sayt_compatible += 1

    def walk(props: dict[str, Any], prefix: str = "") -> None:
        nonlocal total_nodes
        for name, spec in props.items():
            if not isinstance(spec, dict):
                continue
            path = f"{prefix}.{name}" if prefix else name
            total_nodes += 1
            ftype = spec.get("type")

            if ftype == "array":
                bad_array_keys = [k for k in _ARRAY_FORBIDDEN_KEYS if k in spec]
                if "keyPropertyMapping" in spec and spec.get("keyPropertyMapping") != "embedding_vector":
                    bad_array_keys.append("keyPropertyMapping")
                if bad_array_keys:
                    errors.append(
                        f"{path}: Annotation(s) {bad_array_keys} are rejected on array nodes "
                        "(only keyPropertyMapping='embedding_vector' is allowed on array nodes); "
                        "place item annotations on `items`."
                    )
                items = spec.get("items", {})
                item_type = items.get("type")
                if item_type == "object":
                    walk(items.get("properties", {}), prefix=path)
                else:
                    _audit_leaf(path, items)
                continue

            if ftype == "object":
                bad_obj_keys = [k for k in _OBJECT_FORBIDDEN_KEYS if k in spec]
                if bad_obj_keys:
                    errors.append(
                        f"{path}: OBJECT parent nodes cannot set {bad_obj_keys} (INVALID_ARGUMENT)."
                    )
                walk(spec.get("properties", {}), prefix=path)
                continue

            _audit_leaf(path, spec)

    walk(top_level_props)
    if isinstance(derived_props, dict) and derived_props:
        # `derived_properties` in JSON Schema DO consume the 50-field and 1,000-node quotas!
        walk(derived_props, prefix="derived_properties")

    if indexable > max_indexable_fields:
        errors.append(
            f"Indexable leaf count ({indexable}) exceeds the {max_indexable_fields}-field quota "
            "(HTTP 400 INVALID_ARGUMENT)."
        )
    elif indexable >= max_indexable_fields - 2:
        warnings.append(
            f"Indexable leaf count is {indexable}/{max_indexable_fields}; consider removing "
            "unused filter fields to keep quota headroom."
        )

    if searchable > max_searchable_fields:
        errors.append(
            f"Searchable leaf count ({searchable}) exceeds the {max_searchable_fields}-field quota "
            "(HTTP 400 INVALID_ARGUMENT)."
        )

    if retrievable > max_retrievable_fields:
        errors.append(
            f"Retrievable leaf count ({retrievable}) exceeds the {max_retrievable_fields}-field quota "
            "(HTTP 400 INVALID_ARGUMENT)."
        )

    if prefix_matchable > max_prefix_matchable_fields:
        errors.append(
            f"prefixMatchable leaf count ({prefix_matchable}) exceeds the "
            f"{max_prefix_matchable_fields}-field quota (HTTP 400 INVALID_ARGUMENT)."
        )

    if partial_matchable > max_partial_matchable_fields:
        errors.append(
            f"partialMatchable leaf count ({partial_matchable}) exceeds the "
            f"{max_partial_matchable_fields}-field quota (HTTP 400 INVALID_ARGUMENT)."
        )

    if sayt_compatible > max_sayt_compatible_fields:
        errors.append(
            f"saytCompatible leaf count ({sayt_compatible}) exceeds the "
            f"{max_sayt_compatible_fields}-field quota (HTTP 400 INVALID_ARGUMENT)."
        )

    if total_nodes > max_total_fields:
        errors.append(f"Total schema nodes ({total_nodes}) exceed {max_total_fields}.")

    if len(very_high) > 1:
        warnings.append(
            f"Multiple fields marked weight='very_high' ({very_high}); reserve very_high for "
            "at most one short exact identifier to avoid pooled bucket conflation."
        )

    # Cross-check Part 3 <-> Part 4 custom formula signal coupling.
    for raw_sig in formula_custom_fields:
        field_name = raw_sig[2:] if raw_sig.startswith("c.") else raw_sig
        if "." in field_name:
            errors.append(
                f"Formula custom signal 'c.{field_name}' uses a nested path; RANK_BY_FORMULA "
                "only supports top-level numeric fields."
            )
            continue
        if not _CUSTOM_SIGNAL_NAME_RE.match(field_name):
            errors.append(
                f"Formula custom signal 'c.{field_name}' violates identifier syntax "
                "c.[a-zA-Z][a-zA-Z0-9_]*."
            )
            continue
        spec = top_level_props.get(field_name)
        if spec is None:
            errors.append(f"Formula custom signal 'c.{field_name}' is missing from top-level schema.")
            continue
        if spec.get("type") not in {"number", "integer"}:
            errors.append(
                f"Formula custom signal 'c.{field_name}' must be numeric (number/integer), "
                f"got '{spec.get('type')}'."
            )
        if not spec.get("retrievable", False):
            errors.append(
                f"Formula custom signal 'c.{field_name}' has retrievable=false; numeric fields "
                "referenced by RANK_BY_FORMULA must remain retrievable=true."
            )

    return SchemaAuditReport(
        indexable_leaf_count=indexable,
        searchable_leaf_count=searchable,
        retrievable_leaf_count=retrievable,
        prefix_matchable_count=prefix_matchable,
        partial_matchable_count=partial_matchable,
        sayt_compatible_count=sayt_compatible,
        total_node_count=total_nodes,
        very_high_fields=very_high,
        errors=errors,
        warnings=warnings,
    )


def _validate_weight(
    path: str,
    spec: dict[str, Any],
    weight: str,
    very_high: list[str],
    errors: list[str],
    warnings: list[str],
) -> None:
    if weight not in VALID_WEIGHTS:
        errors.append(f"{path}: Invalid weight '{weight}'. Expected one of {sorted(VALID_WEIGHTS)}.")
        return
    if spec.get("type") != "string" or not spec.get("searchable", False):
        errors.append(f"{path}: 'weight' is only allowed on searchable=true string fields.")
        return
    if weight == "very_high":
        very_high.append(path)
    # Single-concept pooling applies to BOTH `high` and `very_high` weights!
    if weight in {"high", "very_high"}:
        lower = path.lower()
        if any(hint in lower for hint in VERBOSE_FIELD_HINTS):
            warnings.append(
                f"{path}: Assigning weight='{weight}' to a verbose text/summary field enables "
                "single-concept pooling (which applies to both 'high' and 'very_high') and can "
                "overpower exact-title matches."
            )
