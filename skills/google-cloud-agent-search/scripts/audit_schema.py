#!/usr/bin/env python3
"""Standalone Discovery Engine v1 JSON Schema Auditor CLI.

Zero third-party dependencies (Python 3.10+ stdlib only), zero network calls.
Validates JSON Schema 2020-12 root keywords, keyPropertyMapping constraints,
object/array parent restrictions (including embedding_vector + required dimension),
high/very_high single-concept pooling warnings, all verified quotas (including
derived_properties), and Part 3 <-> Part 4 c.<field> retrievable=true coupling.

Usage:
  python3 scripts/audit_schema.py schema.json --formula-fields c.popularity_score
  python3 scripts/audit_schema.py schema.json --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

REQUIRED_JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"
VALID_WEIGHTS = frozenset({"very_low", "low", "default", "high", "very_high"})
VERBOSE_FIELD_HINTS = ("summary", "description", "body", "abstract", "content", "transcript")
_ARRAY_FORBIDDEN_KEYS = (
    "indexable",
    "searchable",
    "retrievable",
    "weight",
    "dynamicFacetable",
    "exactSearchable",
    "nested",
    "recommendationsFilterable",
)
_OBJECT_FORBIDDEN_KEYS = ("indexable", "searchable", "retrievable", "weight")
_CUSTOM_SIGNAL_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]*$")


@dataclass
class SchemaAuditReport:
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
) -> SchemaAuditReport:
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

    schema_uri = schema.get("$schema")
    if not isinstance(schema_uri, str) or not schema_uri.strip():
        errors.append(
            f"Root schema is missing '$schema' (required: '{REQUIRED_JSON_SCHEMA_DRAFT}')."
        )
    elif schema_uri.strip() != REQUIRED_JSON_SCHEMA_DRAFT:
        errors.append(
            f"Root '$schema' must be '{REQUIRED_JSON_SCHEMA_DRAFT}', got '{schema_uri}'."
        )

    if schema.get("type") != "object":
        errors.append("Root schema must specify '\"type\": \"object\"'.")

    top_level_props = schema.get("properties")
    if top_level_props is None:
        top_level_props = {}
    elif not isinstance(top_level_props, dict):
        errors.append("Root 'properties' must be a JSON object.")
        top_level_props = {}
    derived_props = schema.get("derived_properties")

    def _validate_weight(path: str, spec: dict[str, Any], weight: Any) -> None:
        if weight not in VALID_WEIGHTS:
            errors.append(
                f"{path}: Invalid weight '{weight}'. Expected one of {sorted(VALID_WEIGHTS)}."
            )
            return
        if spec.get("type") != "string" or not spec.get("searchable", False):
            errors.append(f"{path}: 'weight' is only allowed on searchable=true string fields.")
            return
        if weight == "very_high":
            very_high.append(path)
        if weight in {"high", "very_high"}:
            lower = path.lower()
            if any(hint in lower for hint in VERBOSE_FIELD_HINTS):
                warnings.append(
                    f"{path}: Assigning weight='{weight}' to a verbose field enables "
                    "single-concept pooling (applies to both 'high' and 'very_high') and can "
                    "overpower exact-title matches."
                )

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
                    f"{path}: keyPropertyMapping='{key_mapping}' must not set 'indexable' "
                    "(even indexable=false fails with INVALID_ARGUMENT)."
                )
            if has_explicit_searchable:
                errors.append(
                    f"{path}: keyPropertyMapping='{key_mapping}' must not set 'searchable' "
                    "(INVALID_ARGUMENT)."
                )
            if weight is not None:
                errors.append(
                    f"{path}: keyPropertyMapping='{key_mapping}' must not set 'weight' "
                    "(INVALID_ARGUMENT)."
                )
        else:
            if is_indexable:
                indexable += 1
            if is_searchable:
                searchable += 1
            if weight is not None:
                _validate_weight(path, spec, weight)

        if is_retrievable:
            retrievable += 1
        if spec.get("prefixMatchable"):
            prefix_matchable += 1
        if spec.get("partialMatchable"):
            partial_matchable += 1
        if spec.get("saytCompatible"):
            sayt_compatible += 1

    def _walk(props: Any, prefix: str = "") -> None:
        nonlocal total_nodes
        if not isinstance(props, dict):
            return
        for name, spec in props.items():
            if not isinstance(spec, dict):
                continue
            path = f"{prefix}.{name}" if prefix else name
            total_nodes += 1
            ftype = spec.get("type")

            if ftype == "array":
                bad_array_keys = [k for k in _ARRAY_FORBIDDEN_KEYS if k in spec]
                is_embedding_array = spec.get("keyPropertyMapping") == "embedding_vector"
                if "keyPropertyMapping" in spec and not is_embedding_array:
                    bad_array_keys.append("keyPropertyMapping")
                if bad_array_keys:
                    errors.append(
                        f"{path}: Annotation(s) {bad_array_keys} are rejected on outer array nodes "
                        "(only keyPropertyMapping='embedding_vector' paired with 'dimension' is "
                        "allowed on outer array nodes); place item annotations on 'items'."
                    )
                items = spec.get("items")
                if is_embedding_array:
                    dim = spec.get("dimension")
                    if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
                        errors.append(
                            f"{path}: keyPropertyMapping='embedding_vector' requires a positive "
                            "integer 'dimension' on the outer array node (INVALID_ARGUMENT)."
                        )
                    if not isinstance(items, dict) or items.get("type") != "number":
                        errors.append(
                            f"{path}: keyPropertyMapping='embedding_vector' requires "
                            "items.type == 'number'."
                        )
                elif "dimension" in spec:
                    errors.append(
                        f"{path}: 'dimension' on an array node requires "
                        "keyPropertyMapping='embedding_vector'."
                    )
                if isinstance(items, dict):
                    if items.get("type") == "object":
                        nested_props = items.get("properties")
                        if nested_props is not None and not isinstance(nested_props, dict):
                            errors.append(f"{path}.items.properties must be a JSON object.")
                        else:
                            _walk(nested_props or {}, prefix=path)
                    else:
                        _audit_leaf(path, items)
                continue

            if ftype == "object":
                bad_obj_keys = [k for k in _OBJECT_FORBIDDEN_KEYS if k in spec]
                if bad_obj_keys:
                    errors.append(
                        f"{path}: OBJECT parent nodes cannot set {bad_obj_keys} (INVALID_ARGUMENT)."
                    )
                nested_props = spec.get("properties")
                if nested_props is not None and not isinstance(nested_props, dict):
                    errors.append(f"{path}.properties must be a JSON object.")
                else:
                    _walk(nested_props or {}, prefix=path)
                continue

            _audit_leaf(path, spec)

    _walk(top_level_props)
    if derived_props is not None:
        if not isinstance(derived_props, dict):
            errors.append("'derived_properties' must be a JSON object.")
        elif derived_props:
            _walk(derived_props, prefix="derived_properties")

    if indexable > max_indexable_fields:
        errors.append(f"Indexable leaf count ({indexable}) exceeds {max_indexable_fields}.")
    elif indexable >= max_indexable_fields - 2:
        warnings.append(f"Indexable leaf count is {indexable}/{max_indexable_fields}; low headroom.")

    if searchable > max_searchable_fields:
        errors.append(f"Searchable leaf count ({searchable}) exceeds {max_searchable_fields}.")
    if retrievable > max_retrievable_fields:
        errors.append(f"Retrievable leaf count ({retrievable}) exceeds {max_retrievable_fields}.")
    if prefix_matchable > max_prefix_matchable_fields:
        errors.append(f"prefixMatchable leaf count ({prefix_matchable}) exceeds {max_prefix_matchable_fields}.")
    if partial_matchable > max_partial_matchable_fields:
        errors.append(f"partialMatchable leaf count ({partial_matchable}) exceeds {max_partial_matchable_fields}.")
    if sayt_compatible > max_sayt_compatible_fields:
        errors.append(f"saytCompatible leaf count ({sayt_compatible}) exceeds {max_sayt_compatible_fields}.")
    if total_nodes > max_total_fields:
        errors.append(f"Total schema nodes ({total_nodes}) exceed {max_total_fields}.")
    if len(very_high) > 1:
        warnings.append(
            f"Multiple fields marked weight='very_high' ({very_high}); reserve very_high for "
            "at most one short exact identifier."
        )

    for raw_sig in formula_custom_fields:
        field_name = raw_sig[2:] if raw_sig.startswith("c.") else raw_sig
        if "." in field_name:
            errors.append(
                f"Formula custom signal 'c.{field_name}' uses a nested path; RANK_BY_FORMULA "
                "supports top-level numeric fields only."
            )
            continue
        if not _CUSTOM_SIGNAL_NAME_RE.match(field_name):
            errors.append(
                f"Formula custom signal 'c.{field_name}' violates c.[a-zA-Z][a-zA-Z0-9_]*."
            )
            continue
        spec = top_level_props.get(field_name)
        if spec is None:
            errors.append(f"Formula custom signal 'c.{field_name}' is missing from top-level schema.")
            continue
        if not isinstance(spec, dict):
            errors.append(f"Formula custom signal 'c.{field_name}' property definition must be a JSON object.")
            continue
        if spec.get("type") not in {"number", "integer"}:
            errors.append(
                f"Formula custom signal 'c.{field_name}' must be numeric (number/integer), "
                f"got '{spec.get('type')}'."
            )
        if not spec.get("retrievable", False):
            errors.append(
                f"Formula custom signal 'c.{field_name}' has retrievable=false; numeric fields "
                "referenced in RANK_BY_FORMULA must remain retrievable=true."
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit a Google Cloud Agent Search (Discovery Engine v1) JSON Schema."
    )
    parser.add_argument("schema_path", help="Path to JSON Schema file (or '-' for stdin).")
    parser.add_argument(
        "--formula-fields",
        nargs="*",
        default=[],
        help="Optional custom ranking fields (e.g., c.popularity_score c.margin).",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    try:
        raw_text = sys.stdin.read() if args.schema_path == "-" else Path(args.schema_path).read_text(encoding="utf-8")
        schema = json.loads(raw_text)
        if not isinstance(schema, dict):
            raise ValueError("Schema root must be a JSON object.")
    except Exception as exc:
        print(f"ERROR: Could not read schema: {exc}", file=sys.stderr)
        return 2

    report = audit_schema(schema, formula_custom_fields=args.formula_fields)
    if args.as_json:
        payload = asdict(report)
        payload["ok"] = report.ok
        print(json.dumps(payload, indent=2))
    else:
        status = "PASS" if report.ok else "FAIL"
        print(f"Schema Audit: {status}")
        print(
            f"  Counts: indexable={report.indexable_leaf_count}/50, "
            f"searchable={report.searchable_leaf_count}/50, "
            f"retrievable={report.retrievable_leaf_count}/50, "
            f"prefixMatchable={report.prefix_matchable_count}/10, "
            f"partialMatchable={report.partial_matchable_count}/10, "
            f"saytCompatible={report.sayt_compatible_count}/3, "
            f"total_nodes={report.total_node_count}/1000"
        )
        for err in report.errors:
            print(f"  [ERROR] {err}")
        for warn in report.warnings:
            print(f"  [WARN]  {warn}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
