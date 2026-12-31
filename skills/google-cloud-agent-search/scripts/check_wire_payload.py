#!/usr/bin/env python3
"""Standalone Discovery Engine v1 / v1beta REST Wire-Payload Validator CLI.

Zero required third-party dependencies (Python 3.10+ stdlib only), zero network calls.
Optionally runs strict `google.protobuf.json_format.ParseDict(..., ignore_unknown_fields=False)`
when `google-cloud-discoveryengine` is installed (or fails closed when `--strict-proto` is passed).

Supported `--endpoint` values:
  - search           (SearchRequest, v1 or v1beta)
  - answer           (AnswerQueryRequest, v1)
  - stream_answer    (AnswerQueryRequest for :streamAnswer, v1)
  - create_datastore (DataStore body, v1 or v1beta via --api-version)

Usage:
  python3 scripts/check_wire_payload.py --endpoint search payload.json
  python3 scripts/check_wire_payload.py --endpoint answer answer.json --strict-proto
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_NUMERIC_PROJECT_DS_RE = re.compile(
    r"^projects/\d+/locations/[a-z0-9-]+/collections/[a-z0-9_-]+/dataStores/[a-zA-Z0-9_-]+$"
)
_VALID_FILTERING_LEVELS = frozenset(
    {"FILTERING_LEVEL_UNSPECIFIED", "FILTERING_LEVEL_LOW", "FILTERING_LEVEL_HIGH"}
)


@dataclass
class WireValidationReport:
    endpoint: str
    api_version: str
    proto_checked: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _try_parse_proto(
    endpoint: str, api_version: str, payload: dict[str, Any], *, strict_proto: bool
) -> tuple[bool, list[str]]:
    try:
        from google.protobuf import json_format
        if api_version == "v1beta":
            from google.cloud import discoveryengine_v1beta as de
        else:
            from google.cloud import discoveryengine_v1 as de
    except ImportError:
        if strict_proto:
            return False, [
                "--strict-proto requested, but 'google-cloud-discoveryengine' is not installed."
            ]
        return False, []

    msg_map = {
        "search": de.SearchRequest,
        "answer": de.AnswerQueryRequest,
        "stream_answer": de.AnswerQueryRequest,
        "create_datastore": de.DataStore,
    }
    cls = msg_map[endpoint]
    try:
        json_format.ParseDict(payload, cls()._pb, ignore_unknown_fields=False)
        return True, []
    except Exception as exc:
        return True, [f"Protobuf ParseDict ({api_version} {cls.__name__}) rejected payload: {exc}"]


def validate_wire_payload(
    endpoint: str,
    payload: dict[str, Any],
    *,
    api_version: str = "v1",
    multi_datastore: bool = False,
    strict_proto: bool = False,
) -> WireValidationReport:
    errors: list[str] = []
    warnings: list[str] = []

    if endpoint == "search":
        if payload.get("personalizationSpec") is not None:
            if api_version == "v1beta":
                warnings.append(
                    "personalizationSpec is valid on v1beta at serving time, but does NOT stop "
                    "Configurable Pricing KPI & Personalization add-on billing; use searchAddonSpec for FinOps."
                )
            else:
                errors.append(
                    "personalizationSpec is v1beta-only (invalid on /v1/) and does not control "
                    "Configurable Pricing billing; use v1 SearchRequest.searchAddonSpec."
                )

        ds_specs = payload.get("dataStoreSpecs")
        effective_multi = multi_datastore
        if ds_specs is not None:
            if not isinstance(ds_specs, list):
                errors.append("dataStoreSpecs must be a list.")
            else:
                if len(ds_specs) > 50:
                    errors.append(f"dataStoreSpecs length ({len(ds_specs)}) exceeds 50 DataStore limit.")
                # 1-element dataStoreSpecs routes through the single-DataStore fast path!
                if len(ds_specs) == 1:
                    effective_multi = False
                elif len(ds_specs) > 1:
                    effective_multi = True
                seen_ds: set[str] = set()
                for idx, entry in enumerate(ds_specs):
                    ds_path = entry.get("dataStore", "") if isinstance(entry, dict) else ""
                    if not isinstance(ds_path, str) or not _NUMERIC_PROJECT_DS_RE.match(ds_path):
                        errors.append(
                            f"dataStoreSpecs[{idx}].dataStore ('{ds_path}') must use numeric "
                            "PROJECT_NUMBER (projects/<digits>/locations/.../dataStores/...)."
                        )
                    elif ds_path in seen_ds:
                        errors.append(
                            f"Duplicate dataStoreSpecs entry '{ds_path}' is rejected (INVALID_ARGUMENT)."
                        )
                    else:
                        seen_ds.add(ds_path)

        if effective_multi:
            if payload.get("searchAddonSpec") is not None:
                errors.append("searchAddonSpec is rejected on multi-DataStore blended searches (HTTP 400).")
            if payload.get("queryExpansionSpec") is not None:
                errors.append("queryExpansionSpec is rejected on multi-DataStore blended searches (HTTP 400).")
            if isinstance(payload.get("orderBy"), str) and payload["orderBy"].strip():
                errors.append("orderBy is rejected on multi-DataStore blended searches (HTTP 400).")

        content_spec = payload.get("contentSearchSpec")
        has_summary = isinstance(content_spec, dict) and content_spec.get("summarySpec") is not None
        has_session = bool(payload.get("session"))
        if has_session and has_summary:
            errors.append(
                "SearchRequest.session and contentSearchSpec.summarySpec are mutually exclusive (INVALID_ARGUMENT)."
            )

        addon = payload.get("searchAddonSpec")
        if isinstance(addon, dict) and not effective_multi:
            if has_summary and addon.get("disableSemanticAddOn") is True:
                warnings.append(
                    "Inline summarySpec forces Semantic add-on billing even when disableSemanticAddOn=true."
                )
            if has_session and not has_summary and addon.get("disableGenerativeAnswerAddOn") is not True:
                warnings.append(
                    "Passing SearchRequest.session without disableGenerativeAnswerAddOn=true triggers "
                    "Generative Answer billing on Step 1 :search."
                )
        elif has_session and not has_summary and not effective_multi and addon is None:
            warnings.append(
                "On single-DataStore Configurable Pricing engines, passing SearchRequest.session "
                "without searchAddonSpec.disableGenerativeAnswerAddOn=true triggers Generative Answer billing."
            )

        rfs = payload.get("relevanceFilterSpec")
        if rfs is not None:
            if not isinstance(rfs, dict):
                errors.append("relevanceFilterSpec must be a JSON object.")
            else:
                for wrong_k, right_k in (
                    ("keywordRelevanceThreshold", "keywordSearchThreshold"),
                    ("semanticRelevanceThreshold", "semanticSearchThreshold"),
                ):
                    if wrong_k in rfs:
                        errors.append(
                            f"Unknown RelevanceFilterSpec field '{wrong_k}'; use '{right_k}' "
                            "(wrapping a RelevanceThresholdSpec object)."
                        )
                for key in ("keywordSearchThreshold", "semanticSearchThreshold"):
                    if key in rfs and rfs[key] is not None and not isinstance(rfs[key], dict):
                        errors.append(
                            f"relevanceFilterSpec.{key} must be a RelevanceThresholdSpec object "
                            "(e.g., {'relevanceThreshold': 'LOW'}), not a bare float/string (HTTP 400)."
                        )

        raw_expr = payload.get("rankingExpression")
        if isinstance(raw_expr, str) and raw_expr.strip():
            backend = payload.get("rankingExpressionBackend")
            if backend != "RANK_BY_FORMULA":
                es = payload.get("embeddingSpec")
                has_vectors = (
                    isinstance(es, dict)
                    and isinstance(es.get("embeddingVectors"), list)
                    and len(es["embeddingVectors"]) > 0
                )
                if not has_vectors:
                    errors.append(
                        "Non-empty rankingExpression without rankingExpressionBackend='RANK_BY_FORMULA' "
                        "defaults to RANK_BY_EMBEDDING and requires non-empty embeddingSpec.embeddingVectors."
                    )

    elif endpoint in {"answer", "stream_answer"}:
        ans_spec = payload.get("answerGenerationSpec")
        if isinstance(ans_spec, dict):
            if "groundingSpec" in ans_spec and ans_spec["groundingSpec"] is not None:
                errors.append(
                    "groundingSpec must be a top-level field on AnswerQueryRequest, NOT nested inside "
                    "answerGenerationSpec (HTTP 400)."
                )
            if not ans_spec.get("answerLanguageCode"):
                warnings.append(
                    "answerGenerationSpec.answerLanguageCode is unset; Engine-level :answer has no "
                    "DataStore language fallback and relies on query auto-detection / 'en'."
                )

        gspec = payload.get("groundingSpec")
        if isinstance(gspec, dict) and gspec.get("filteringLevel") is not None:
            lvl = gspec["filteringLevel"]
            if lvl not in _VALID_FILTERING_LEVELS:
                errors.append(
                    f"groundingSpec.filteringLevel='{lvl}' is invalid (HTTP 400); "
                    "use 'FILTERING_LEVEL_LOW' or 'FILTERING_LEVEL_HIGH'."
                )

        sspec = payload.get("searchSpec")
        if isinstance(sspec, dict) and isinstance(sspec.get("searchResultList"), dict):
            query_obj = payload.get("query")
            has_qid = isinstance(query_obj, dict) and bool(query_obj.get("queryId"))
            if payload.get("session") or has_qid:
                warnings.append(
                    "Both session/queryId and searchSpec.searchResultList are set; clear session/queryId "
                    "when falling back to inline searchResultList."
                )
            raw_results = sspec["searchResultList"].get("searchResults")
            if raw_results is None:
                raw_results = []
            if not isinstance(raw_results, list):
                errors.append("searchSpec.searchResultList.searchResults must be a JSON list.")
            else:
                for idx, item in enumerate(raw_results):
                    if not isinstance(item, dict) or (
                        "unstructuredDocumentInfo" not in item and "chunkInfo" not in item
                    ):
                        errors.append(
                            f"searchSpec.searchResultList.searchResults[{idx}] must contain "
                            "'unstructuredDocumentInfo' (with inline excerpts) or 'chunkInfo', never bare {'document': ...}."
                        )
                    elif "unstructuredDocumentInfo" in item:
                        udi = item["unstructuredDocumentInfo"]
                        if not isinstance(udi, dict):
                            errors.append(f"searchResults[{idx}].unstructuredDocumentInfo must be a JSON object.")
                        else:
                            if udi.get("extractiveAnswers"):
                                warnings.append(
                                    f"searchResults[{idx}].unstructuredDocumentInfo.extractiveAnswers is "
                                    "deprecated and has no effect on answer generation; use extractiveSegments or documentContexts."
                                )
                            if not (udi.get("extractiveSegments") or udi.get("documentContexts")):
                                errors.append(
                                    f"searchResults[{idx}].unstructuredDocumentInfo must include inline "
                                    "extractiveSegments or documentContexts (Discovery Engine does not re-fetch by name)."
                                )

        qu = payload.get("queryUnderstandingSpec")
        rep = qu.get("queryRephraserSpec") if isinstance(qu, dict) else None
        if isinstance(rep, dict) and rep.get("maxRephraseSteps") is not None:
            raw_steps = rep["maxRephraseSteps"]
            if isinstance(raw_steps, bool) or not isinstance(raw_steps, int):
                errors.append("queryRephraserSpec.maxRephraseSteps must be an integer.")
            elif endpoint == "stream_answer" and raw_steps > 1:
                errors.append(":streamAnswer enforces queryRephraserSpec.maxRephraseSteps <= 1 (HTTP 400).")
            elif endpoint == "answer" and raw_steps > 5:
                errors.append(":answer enforces queryRephraserSpec.maxRephraseSteps <= 5 (HTTP 400).")

    elif endpoint == "create_datastore":
        if payload.get("languageInfo") is not None and api_version != "v1beta":
            errors.append(
                "DataStore.languageInfo is v1beta-only and fails on /v1/ (HTTP 400); "
                "POST CreateDataStore to /v1beta/."
            )
        if isinstance(payload.get("languageInfo"), dict) and payload["languageInfo"].get("languageCode") == "en":
            warnings.append(
                "Observed behavior (subject to change): languageInfo.languageCode='en' places the "
                "DataStore on an English-only embedding slot, yielding zero dense cross-lingual hits "
                "for non-English Mode 2 searches; omit languageInfo on ds-en for bidirectional discovery."
            )
        cc = payload.get("contentConfig")
        dpc = payload.get("documentProcessingConfig")
        has_chunking = isinstance(dpc, dict) and dpc.get("chunkingConfig") is not None
        if cc == "NO_CONTENT" and has_chunking:
            errors.append("contentConfig='NO_CONTENT' must not include documentProcessingConfig.chunkingConfig.")

    else:
        errors.append(
            f"Unsupported endpoint '{endpoint}'. Expected: search, answer, stream_answer, create_datastore."
        )
        return WireValidationReport(endpoint=endpoint, api_version=api_version, errors=errors)

    proto_checked, proto_errs = _try_parse_proto(endpoint, api_version, payload, strict_proto=strict_proto)
    errors.extend(proto_errs)
    return WireValidationReport(
        endpoint=endpoint,
        api_version=api_version,
        proto_checked=proto_checked,
        errors=errors,
        warnings=warnings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a Google Cloud Agent Search (Discovery Engine) REST JSON payload."
    )
    parser.add_argument(
        "--endpoint",
        required=True,
        choices=["search", "answer", "stream_answer", "create_datastore"],
        help="Target Discovery Engine REST endpoint type.",
    )
    parser.add_argument(
        "--api-version",
        default="v1",
        choices=["v1", "v1beta"],
        help="Target API version (default: v1; use v1beta for DataStore.languageInfo).",
    )
    parser.add_argument(
        "--multi-datastore",
        action="store_true",
        help="Enforce multi-DataStore blended search restrictions on :search (overridden if dataStoreSpecs has 1 item).",
    )
    parser.add_argument(
        "--strict-proto",
        action="store_true",
        help="Fail if google-cloud-discoveryengine is not installed for protobuf ParseDict verification.",
    )
    parser.add_argument("payload_path", help="Path to JSON payload file (or '-' for stdin).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    try:
        raw_text = sys.stdin.read() if args.payload_path == "-" else Path(args.payload_path).read_text(encoding="utf-8")
        payload = json.loads(raw_text)
        if not isinstance(payload, dict):
            raise ValueError("Payload root must be a JSON object.")
    except Exception as exc:
        print(f"ERROR: Could not read payload JSON: {exc}", file=sys.stderr)
        return 2

    report = validate_wire_payload(
        args.endpoint,
        payload,
        api_version=args.api_version,
        multi_datastore=args.multi_datastore,
        strict_proto=args.strict_proto,
    )
    if args.as_json:
        out = asdict(report)
        out["ok"] = report.ok
        print(json.dumps(out, indent=2))
    else:
        proto_tag = " + protobuf ParseDict" if report.proto_checked else ""
        print(f"Wire Payload Check ({report.endpoint} / {report.api_version}{proto_tag}): {'PASS' if report.ok else 'FAIL'}")
        for err in report.errors:
            print(f"  [ERROR] {err}")
        for warn in report.warnings:
            print(f"  [WARN]  {warn}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
