"""Verified Discovery Engine v1 request builders for Search + AI Overviews.

Wire-schema verified against public Discovery Engine v1 protos:
  1. `groundingSpec` is a TOP-LEVEL field on `AnswerQueryRequest` (sibling to
     `answerGenerationSpec`), using `FILTERING_LEVEL_LOW` / `FILTERING_LEVEL_HIGH`.
  2. `SearchRequest.relevanceFilterSpec` wraps `RelevanceThresholdSpec` messages
     (e.g., `{"semanticRelevanceThreshold": 0.15}` or `{"relevanceThreshold": "LOW"}`),
     never bare floats.
  3. `searchSpec.searchResultList.searchResults[]` requires `unstructuredDocumentInfo`
     (with inline `extractiveSegments` / `documentContexts`) or `chunkInfo` — Agent
     Search does not re-fetch documents by resource name alone.
  4. `searchAddonSpec` and `queryExpansionSpec` are single-DataStore features and
     are rejected on multi-DataStore blended searches (`INVALID_ARGUMENT`); guard
     them explicitly via `is_multi_datastore_engine`.
  5. `:streamAnswer` (`StreamAnswerQuery`) enforces `maxRephraseSteps <= 1`, whereas
     unary `:answer` (`AnswerQuery`) supports up to 5.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

DEFAULT_GEMINI_CITATION_PREAMBLE = (
    "Given a user query and a list of sources, write a concise response that cites "
    "individual sources as comprehensively as possible. Each source is independent and "
    "might repeat or contradict content from other sources. Format key takeaways as short "
    "bullet points when comparing multiple facts."
)


class RelevanceThreshold(str, Enum):
    """Public v1 SearchRequest.RelevanceThreshold enum (opaque backend cutoffs)."""

    LOWEST = "LOWEST"  # Disables Stage 1 score filtering
    LOW = "LOW"        # Recommended production baseline
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class GroundingFilteringLevel(str, Enum):
    """Exact public v1 AnswerQueryRequest.GroundingSpec.FilteringLevel enum values."""

    UNSPECIFIED = "FILTERING_LEVEL_UNSPECIFIED"
    LOW = "FILTERING_LEVEL_LOW"
    HIGH = "FILTERING_LEVEL_HIGH"


@dataclass(frozen=True)
class RelevanceThresholdSpec:
    """Public v1 SearchRequest.RelevanceFilterSpec.RelevanceThresholdSpec oneof message."""

    relevance_threshold: RelevanceThreshold | None = None
    semantic_relevance_threshold: float | None = None

    def to_dict(self) -> dict[str, Any]:
        if (self.relevance_threshold is None) == (self.semantic_relevance_threshold is None):
            raise ValueError(
                "RelevanceThresholdSpec requires exactly one of `relevance_threshold` "
                "or `semantic_relevance_threshold`."
            )
        if self.relevance_threshold is not None:
            return {"relevanceThreshold": self.relevance_threshold.value}
        val = float(self.semantic_relevance_threshold)  # type: ignore[arg-type]
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"semantic_relevance_threshold must be in [0.0, 1.0], got {val}.")
        return {"semanticRelevanceThreshold": val}


@dataclass(frozen=True)
class SearchRequestOptions:
    """Typed knobs for building a public Discovery Engine v1 `:search` payload."""

    query: str
    page_size: int = 10
    retrieval_locale: str = "en-US"
    # Multi-DataStore blended searches disallow `searchAddonSpec` and `queryExpansionSpec`.
    is_multi_datastore_engine: bool = False
    # Inline AI Overview options (omit or disable for decoupled two-step `:search` -> `:answer`).
    include_inline_summary: bool = False
    summary_language_code: str = "en"
    summary_result_count: int = 5
    ignore_low_relevant_content: bool = True
    custom_preamble: str | None = None
    model_version: str = "stable"
    # Two-step session persistence (`sessions/-` mints a new session).
    session_resource: str | None = None
    search_result_persistence_count: int = 5
    suppress_search_llm_billing_on_session: bool = True
    # Recall, expansion, and extractive content controls.
    enable_query_expansion: bool = False
    pin_unexpanded_results: bool = False
    order_by: str | None = None
    relevance_threshold: RelevanceThreshold = RelevanceThreshold.LOW
    keyword_threshold_spec: RelevanceThresholdSpec | None = None
    semantic_threshold_spec: RelevanceThresholdSpec | None = None
    # `extractiveContentSpec` applies to CONTENT_REQUIRED / chat-enabled DataStores;
    # on chunked stores, keep `max_extractive_answers = 0`.
    include_extractive_content: bool = True
    max_extractive_segments: int = 2
    max_extractive_answers: int = 0
    is_chunked_datastore: bool = False
    return_snippets: bool = True
    # Opt-in per-request Configurable Pricing switches (single-DataStore only).
    enable_search_addon_spec: bool = False
    disable_semantic_add_on: bool = False
    disable_kpi_personalization_add_on: bool = False
    filter_expr: str | None = None


def build_search_payload(opts: SearchRequestOptions) -> dict[str, Any]:
    """Construct a schema-valid public Discovery Engine v1 `:search` request payload."""
    if not opts.query.strip():
        raise ValueError("query cannot be empty.")

    if opts.is_multi_datastore_engine:
        if opts.enable_search_addon_spec:
            raise ValueError(
                "SearchRequest.searchAddonSpec is rejected on multi-DataStore blended searches (INVALID_ARGUMENT)."
            )
        if opts.enable_query_expansion:
            raise ValueError(
                "SearchRequest.queryExpansionSpec is rejected on multi-DataStore blended searches (INVALID_ARGUMENT)."
            )

    content_search_spec: dict[str, Any] = {
        "snippetSpec": {"returnSnippet": opts.return_snippets},
    }

    if opts.include_extractive_content:
        if opts.is_chunked_datastore and opts.max_extractive_answers > 0:
            raise ValueError(
                "maxExtractiveAnswerCount must be 0 on chunked DataStores."
            )
        content_search_spec["extractiveContentSpec"] = {
            "maxExtractiveSegmentCount": opts.max_extractive_segments,
            "maxExtractiveAnswerCount": opts.max_extractive_answers,
            "returnExtractiveSegmentScore": True,
        }

    if opts.include_inline_summary:
        summary_spec: dict[str, Any] = {
            "summaryResultCount": opts.summary_result_count,
            "includeCitations": True,
            "ignoreAdversarialQuery": True,
            "ignoreNonSummarySeekingQuery": True,
            "ignoreLowRelevantContent": opts.ignore_low_relevant_content,
            "ignoreJailBreakingQuery": True,
            # Always set explicitly: top-level SearchRequest.languageCode NEVER sets summary language.
            "languageCode": opts.summary_language_code,
            "modelSpec": {"version": opts.model_version},
        }
        if opts.custom_preamble:
            summary_spec["modelPromptSpec"] = {"preamble": opts.custom_preamble}
        content_search_spec["summarySpec"] = summary_spec

    payload: dict[str, Any] = {
        "query": opts.query,
        "pageSize": min(max(opts.page_size, 1), 100),
        # Sets retrieval locale ONLY (never controls AI Overview output language).
        "languageCode": opts.retrieval_locale,
        "contentSearchSpec": content_search_spec,
        "relevanceThreshold": opts.relevance_threshold.value,
    }

    if opts.filter_expr:
        payload["filter"] = opts.filter_expr

    if opts.order_by:
        payload["orderBy"] = opts.order_by

    if opts.enable_query_expansion:
        payload["queryExpansionSpec"] = {
            "condition": "AUTO",
            # Only alters interleaving vs. pinning when `orderBy` is non-empty.
            "pinUnexpandedResults": opts.pin_unexpanded_results,
        }

    if opts.keyword_threshold_spec is not None or opts.semantic_threshold_spec is not None:
        rfs: dict[str, Any] = {}
        if opts.keyword_threshold_spec is not None:
            rfs["keywordSearchThreshold"] = opts.keyword_threshold_spec.to_dict()
        if opts.semantic_threshold_spec is not None:
            rfs["semanticSearchThreshold"] = opts.semantic_threshold_spec.to_dict()
        payload["relevanceFilterSpec"] = rfs

    if opts.session_resource:
        payload["session"] = opts.session_resource
        payload["sessionSpec"] = {
            "searchResultPersistenceCount": max(1, opts.search_result_persistence_count)
        }

    # Attach `searchAddonSpec` when explicitly opted in OR when passing `session` on a
    # single-DataStore engine to prevent Step 1 `:search` from incurring generative billing.
    should_emit_addon_spec = (
        not opts.is_multi_datastore_engine
        and (
            opts.enable_search_addon_spec
            or (
                opts.session_resource is not None
                and not opts.include_inline_summary
                and opts.suppress_search_llm_billing_on_session
            )
        )
    )
    if should_emit_addon_spec:
        disable_gen = not opts.include_inline_summary and (
            opts.suppress_search_llm_billing_on_session or opts.session_resource is None
        )
        # Verified Configurable Pricing rule: inline generative summary forces Semantic billing.
        disable_sem = False if opts.include_inline_summary else opts.disable_semantic_add_on
        payload["searchAddonSpec"] = {
            "disableSemanticAddOn": disable_sem,
            "disableKpiPersonalizationAddOn": opts.disable_kpi_personalization_add_on,
            "disableGenerativeAnswerAddOn": disable_gen,
        }

    return payload


def build_unstructured_search_result_entry(
    *,
    document_name: str,
    uri: str,
    title: str,
    extractive_segments: list[str],
) -> dict[str, Any]:
    """Build a valid v1 `SearchResultList.SearchResult` using `unstructuredDocumentInfo`.

    Agent Search does NOT re-fetch documents by name inside `searchResultList`;
    entries lacking inline `extractiveSegments` or `documentContexts` are dropped.
    """
    if not extractive_segments:
        raise ValueError(
            "searchResultList entries must include inline extractiveSegments (or documentContexts) "
            "or Agent Search drops them and returns NO_RELEVANT_CONTENT."
        )
    return {
        "unstructuredDocumentInfo": {
            "document": document_name,
            "uri": uri,
            "title": title,
            "extractiveSegments": [{"content": seg} for seg in extractive_segments],
        }
    }


def build_answer_payload(
    *,
    query: str,
    answer_language_code: str = "en",
    session: str | None = None,
    query_id: str | None = None,
    search_result_entries: list[dict[str, Any]] | None = None,
    custom_preamble: str | None = DEFAULT_GEMINI_CITATION_PREAMBLE,
    model_version: str = "stable",
    grounding_level: GroundingFilteringLevel = GroundingFilteringLevel.HIGH,
    enable_safety_spec: bool = True,
    enable_related_questions: bool = False,
    max_rephrase_steps: int = 1,
    streaming: bool = False,
) -> dict[str, Any]:
    """Construct a schema-valid Discovery Engine v1 `:answer` / `:streamAnswer` payload.

    Notes:
      - `groundingSpec` is TOP-LEVEL on `AnswerQueryRequest` (sibling to `answerGenerationSpec`).
      - `streaming=True` (`:streamAnswer`) rejects `max_rephrase_steps > 1` (`INVALID_ARGUMENT`);
        unary `:answer` allows up to 5 (keeping `<= 1` + `enable_related_questions=False` stays on
        ENTERPRISE Core LLM billing).
      - Pass `session` + `query_id` (with matching `query` text) OR valid `search_result_entries`
        (`unstructuredDocumentInfo` / `chunkInfo`) to avoid double Search billing.
    """
    if not query.strip():
        raise ValueError("query cannot be empty.")
    if query_id and not session:
        raise ValueError("`session` must be provided alongside `query_id` to reuse persisted search results.")
    if streaming and max_rephrase_steps > 1:
        raise ValueError("StreamAnswerQuery (:streamAnswer) rejects maxRephraseSteps > 1 (INVALID_ARGUMENT).")
    if not streaming and max_rephrase_steps > 5:
        raise ValueError("AnswerQuery (:answer) allows maxRephraseSteps <= 5.")

    query_obj: dict[str, Any] = {"text": query}
    if query_id:
        query_obj["queryId"] = query_id

    answer_gen_spec: dict[str, Any] = {
        "includeCitations": True,
        "ignoreAdversarialQuery": True,
        "ignoreNonAnswerSeekingQuery": True,
        "ignoreLowRelevantContent": True,
        "ignoreJailBreakingQuery": True,
        # Engine-level `:answer` has NO DataStore language fallback; always set explicitly.
        "answerLanguageCode": answer_language_code,
        "modelSpec": {"modelVersion": model_version},
    }
    if custom_preamble:
        answer_gen_spec["promptSpec"] = {"preamble": custom_preamble}

    payload: dict[str, Any] = {
        "query": query_obj,
        "answerGenerationSpec": answer_gen_spec,
        # TOP-LEVEL on AnswerQueryRequest (field 6), sibling to answerGenerationSpec!
        "groundingSpec": {
            "includeGroundingSupports": True,
            "filteringLevel": grounding_level.value,
        },
        "safetySpec": {"enable": enable_safety_spec},
        "queryUnderstandingSpec": {
            "queryRephraserSpec": {
                "disable": max_rephrase_steps <= 0,
                "maxRephraseSteps": max(0, max_rephrase_steps),
            }
        },
        "relatedQuestionsSpec": {"enable": enable_related_questions},
    }

    if session:
        payload["session"] = session

    if search_result_entries:
        for entry in search_result_entries:
            if "unstructuredDocumentInfo" not in entry and "chunkInfo" not in entry:
                raise ValueError(
                    "Each searchResultList entry must contain `unstructuredDocumentInfo` or `chunkInfo` "
                    "(bare `document` is rejected with HTTP 400)."
                )
        payload["searchSpec"] = {
            "searchResultList": {"searchResults": search_result_entries}
        }

    return payload
