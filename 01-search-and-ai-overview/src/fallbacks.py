"""Exhaustive skipped-reason router, UTF-8 byte-safe citation resolver, and rankSignals parser.

Fixes verified against public Discovery Engine v1 protos:
  - `Answer.State` has NO `"SKIPPED"` enum; skipped answers arrive with
    `state: "SUCCEEDED"` and non-empty `answerSkippedReasons`.
  - Citation `startIndex`/`endIndex` are `int64` (serialized as JSON strings in
    REST, omitted when 0) representing **UTF-8 byte offsets**, not Python `str` indices.
  - Supports `unstructuredDocumentInfo`, `chunkInfo`, and `structuredDocumentInfo`
    references plus `groundingSupports` and `:search` `summaryWithMetadata`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FallbackDecision:
    """Actionable UI & observability directive when an AI Overview is skipped."""

    skipped_reason: str
    ui_action: str          # 'hide_panel', 'show_fallback_notice', 'retry_async', 'alert_ops'
    user_message: str | None
    log_severity: str       # 'INFO', 'WARNING', 'ERROR'


SKIPPED_REASON_POLICY: dict[str, FallbackDecision] = {
    "SUMMARY_SKIPPED_REASON_UNSPECIFIED": FallbackDecision(
        "SUMMARY_SKIPPED_REASON_UNSPECIFIED", "hide_panel", None, "WARNING"
    ),
    "ANSWER_SKIPPED_REASON_UNSPECIFIED": FallbackDecision(
        "ANSWER_SKIPPED_REASON_UNSPECIFIED", "hide_panel", None, "WARNING"
    ),
    "ADVERSARIAL_QUERY_IGNORED": FallbackDecision(
        "ADVERSARIAL_QUERY_IGNORED", "hide_panel", None, "INFO"
    ),
    "JAIL_BREAKING_QUERY_IGNORED": FallbackDecision(
        "JAIL_BREAKING_QUERY_IGNORED", "hide_panel", None, "INFO"
    ),
    "NON_SUMMARY_SEEKING_QUERY_IGNORED": FallbackDecision(
        "NON_SUMMARY_SEEKING_QUERY_IGNORED", "hide_panel", None, "INFO"
    ),
    "NON_ANSWER_SEEKING_QUERY_IGNORED": FallbackDecision(
        "NON_ANSWER_SEEKING_QUERY_IGNORED", "hide_panel", None, "INFO"
    ),
    "NON_SUMMARY_SEEKING_QUERY_IGNORED_V2": FallbackDecision(
        "NON_SUMMARY_SEEKING_QUERY_IGNORED_V2", "hide_panel", None, "INFO"
    ),
    "NON_ANSWER_SEEKING_QUERY_IGNORED_V2": FallbackDecision(
        "NON_ANSWER_SEEKING_QUERY_IGNORED_V2", "hide_panel", None, "INFO"
    ),
    "OUT_OF_DOMAIN_QUERY_IGNORED": FallbackDecision(
        "OUT_OF_DOMAIN_QUERY_IGNORED",
        "show_fallback_notice",
        "No closely matching catalog articles were found for an AI overview.",
        "INFO",
    ),
    "NO_RELEVANT_CONTENT": FallbackDecision(
        "NO_RELEVANT_CONTENT",
        "show_fallback_notice",
        "Showing direct search results; available excerpts did not fully answer this question.",
        "INFO",
    ),
    "POTENTIAL_POLICY_VIOLATION": FallbackDecision(
        "POTENTIAL_POLICY_VIOLATION", "hide_panel", None, "WARNING"
    ),
    "CUSTOMER_POLICY_VIOLATION": FallbackDecision(
        "CUSTOMER_POLICY_VIOLATION", "hide_panel", None, "INFO"
    ),
    "USER_DEFINED_CLASSIFICATION_QUERY_IGNORED": FallbackDecision(
        "USER_DEFINED_CLASSIFICATION_QUERY_IGNORED", "hide_panel", None, "INFO"
    ),
    "LOW_GROUNDED_ANSWER": FallbackDecision(
        "LOW_GROUNDED_ANSWER",
        "show_fallback_notice",
        "An AI overview was withheld because retrieved sources did not meet grounding confidence.",
        "INFO",
    ),
    "UNHELPFUL_ANSWER": FallbackDecision(
        "UNHELPFUL_ANSWER", "hide_panel", None, "INFO"
    ),
    "TIME_OUT": FallbackDecision(
        "TIME_OUT",
        "retry_async",
        "AI overview timed out; showing instant search results.",
        "WARNING",
    ),
    "LLM_ADDON_NOT_ENABLED": FallbackDecision(
        "LLM_ADDON_NOT_ENABLED",
        "alert_ops",
        None,
        "ERROR",
    ),
}


def resolve_skipped_reasons(reasons: list[str]) -> FallbackDecision:
    """Pick the highest-priority UI/ops fallback directive for a list of skip enums."""
    if not reasons:
        return FallbackDecision("NONE", "hide_panel", None, "INFO")

    priority = {"ERROR": 3, "WARNING": 2, "INFO": 1}
    resolved = [
        SKIPPED_REASON_POLICY.get(
            r, FallbackDecision(r, "hide_panel", None, "WARNING")
        )
        for r in reasons
    ]
    resolved.sort(key=lambda d: -priority.get(d.log_severity, 0))
    return resolved[0]


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def slice_utf8_bytes(text: str, start_byte: int, end_byte: int) -> str:
    """Slice text using Discovery Engine UTF-8 byte offsets safely across multibyte characters."""
    raw = text.encode("utf-8")
    lo = max(0, min(start_byte, len(raw)))
    hi = max(lo, min(end_byte, len(raw)))
    return raw[lo:hi].decode("utf-8", errors="replace")


def _extract_reference_metadata(ref: dict[str, Any], idx: int) -> dict[str, Any]:
    """Handle chunkInfo, unstructuredDocumentInfo, and structuredDocumentInfo references."""
    if "chunkInfo" in ref:
        chunk = ref["chunkInfo"]
        meta = chunk.get("documentMetadata", {})
        return {
            "reference_id": idx,
            "kind": "chunk",
            "title": meta.get("title", ""),
            "uri": meta.get("uri", ""),
            "content_excerpt": str(chunk.get("content", ""))[:240],
        }
    if "unstructuredDocumentInfo" in ref:
        u = ref["unstructuredDocumentInfo"]
        chunks = u.get("chunkContents", [])
        excerpt = chunks[0].get("content", "") if chunks else ""
        return {
            "reference_id": idx,
            "kind": "unstructured_document",
            "title": u.get("title", ""),
            "uri": u.get("uri", ""),
            "content_excerpt": str(excerpt)[:240],
        }
    s = ref.get("structuredDocumentInfo", {})
    return {
        "reference_id": idx,
        "kind": "structured_document",
        "title": s.get("title", ""),
        "uri": s.get("uri", ""),
        "content_excerpt": "",
    }


def parse_extractive_segments(search_response: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract ranked extractive segments and automatic `rankSignals` from `:search` results.

    Note: `rankSignals` populates automatically on default structured, unstructured,
    chunking, and blended configs (not Basic Website Search). `defaultRank` is float.
    """
    items: list[dict[str, Any]] = []
    for item in search_response.get("results", []):
        doc = item.get("document", {})
        derived = doc.get("derivedStructData", {})
        segments = derived.get("extractive_segments", [])
        snippets = derived.get("snippets", [])
        rank_signals = item.get("rankSignals", {})
        default_rank_raw = rank_signals.get("defaultRank")
        default_rank: float | None = float(default_rank_raw) if default_rank_raw is not None else None
        items.append(
            {
                "id": item.get("id") or doc.get("id"),
                "document_name": doc.get("name", ""),
                "title": derived.get("title") or doc.get("structData", {}).get("title", ""),
                "link": derived.get("link") or doc.get("structData", {}).get("uri", ""),
                "segments": [
                    {
                        "content": s.get("content", ""),
                        "page": s.get("pageNumber"),
                        "score": s.get("relevanceScore"),
                    }
                    for s in segments
                ],
                "snippet": snippets[0].get("snippet", "") if snippets else "",
                "default_rank": default_rank,
                "semantic_score": rank_signals.get("semanticSimilarityScore"),
                "keyword_score": rank_signals.get("keywordSimilarityScore"),
            }
        )
    return items


def parse_search_summary_citations(search_response: dict[str, Any]) -> dict[str, Any]:
    """Parse inline `:search` `summary.summaryWithMetadata` citations and skipped reasons."""
    summary = search_response.get("summary", {})
    skipped = summary.get("summarySkippedReasons", [])
    meta = summary.get("summaryWithMetadata", {})
    # Citation byte offsets index `summaryWithMetadata.summary` (without inline `[1]` markers).
    text = meta.get("summary") or summary.get("summaryText", "")
    refs = meta.get("references", [])
    cit_meta = meta.get("citationMetadata", {})

    citations = []
    for cit in cit_meta.get("citations", []):
        start_b = _safe_int(cit.get("startIndex"), 0)
        end_b = _safe_int(cit.get("endIndex"), 0)
        sources = []
        for src in cit.get("sources", []):
            # Proto3 REST JSON omits `referenceIndex: 0`, so absent/None means index 0.
            if "referenceIndex" not in src or src["referenceIndex"] is None:
                idx = 0
            else:
                idx = _safe_int(src["referenceIndex"], -1)
            if 0 <= idx < len(refs):
                r = refs[idx]
                sources.append(
                    {
                        "reference_index": idx,
                        "title": r.get("title", ""),
                        "uri": r.get("uri") or r.get("document", ""),
                        "document": r.get("document", ""),
                    }
                )
        citations.append(
            {
                "start_byte": start_b,
                "end_byte": end_b,
                "cited_text": slice_utf8_bytes(text, start_b, end_b),
                "sources": sources,
            }
        )

    fallback = resolve_skipped_reasons(skipped) if skipped else None
    return {
        "summary_text": text,
        "citations": citations,
        "skipped_reasons": skipped,
        "fallback": fallback,
    }


def parse_answer_citations(answer_response: dict[str, Any]) -> dict[str, Any]:
    """Parse `:answer` / `:streamAnswer` text, groundingScore, citations, groundingSupports, and skips.

    Important: `Answer.State` has no `"SKIPPED"` state — skipped answers return
    `state: "SUCCEEDED"` (or `"FAILED"`) with non-empty `answerSkippedReasons`.
    """
    answer = answer_response.get("answer", {})
    state = answer.get("state", "STATE_UNSPECIFIED")
    skipped = answer.get("answerSkippedReasons", [])
    text = answer.get("answerText", "")
    refs = answer.get("references", [])

    citations = []
    for cit in answer.get("citations", []):
        start_b = _safe_int(cit.get("startIndex"), 0)
        end_b = _safe_int(cit.get("endIndex"), 0)
        sources = []
        for src in cit.get("sources", []):
            idx = _safe_int(src.get("referenceId"), -1)
            if 0 <= idx < len(refs):
                sources.append(_extract_reference_metadata(refs[idx], idx))
        citations.append(
            {
                "start_byte": start_b,
                "end_byte": end_b,
                "cited_text": slice_utf8_bytes(text, start_b, end_b),
                "sources": sources,
            }
        )

    grounding_supports = []
    for gs in answer.get("groundingSupports", []):
        start_b = _safe_int(gs.get("startIndex"), 0)
        end_b = _safe_int(gs.get("endIndex"), 0)
        grounding_supports.append(
            {
                "start_byte": start_b,
                "end_byte": end_b,
                "supported_text": slice_utf8_bytes(text, start_b, end_b),
                "grounding_score": gs.get("groundingScore"),
                "sources": [
                    _extract_reference_metadata(refs[idx], idx)
                    for src in gs.get("sources", [])
                    if 0 <= (idx := _safe_int(src.get("referenceId"), -1)) < len(refs)
                ],
            }
        )

    fallback = resolve_skipped_reasons(skipped) if skipped else None
    return {
        "state": state,
        "answer_text": text,
        "grounding_score": answer.get("groundingScore"),
        "citations": citations,
        "grounding_supports": grounding_supports,
        "skipped_reasons": skipped,
        "fallback": fallback,
    }
