"""Unit & wire-contract tests for Part 1: Google Cloud Agent Search + AI Overviews."""

from __future__ import annotations

import pytest

from src.client import SearchAndOverviewClient, choose_overview_architecture
from src.config import AgentSearchOverviewConfig
from src.fallbacks import (
    SKIPPED_REASON_POLICY,
    parse_answer_citations,
    parse_search_summary_citations,
    resolve_skipped_reasons,
    slice_utf8_bytes,
)
from src.specs import (
    GroundingFilteringLevel,
    RelevanceThreshold,
    RelevanceThresholdSpec,
    SearchRequestOptions,
    build_answer_payload,
    build_search_payload,
    build_unstructured_search_result_entry,
)


def test_search_payload_wire_schema_relevance_filter_and_multi_ds_guards() -> None:
    payload = build_search_payload(
        SearchRequestOptions(
            query="quarterly media licensing trends",
            retrieval_locale="en-US",
            include_inline_summary=True,
            summary_language_code="es",
            enable_search_addon_spec=True,
            disable_semantic_add_on=True,
            relevance_threshold=RelevanceThreshold.LOWEST,
            keyword_threshold_spec=RelevanceThresholdSpec(relevance_threshold=RelevanceThreshold.LOW),
            semantic_threshold_spec=RelevanceThresholdSpec(semantic_relevance_threshold=0.25),
            enable_query_expansion=True,
            order_by="publish_date desc",
            pin_unexpanded_results=False,
        )
    )
    assert payload["languageCode"] == "en-US"
    assert payload["contentSearchSpec"]["summarySpec"]["languageCode"] == "es"
    # Inline summary forces Semantic billing even when disable_semantic_add_on=True.
    assert payload["searchAddonSpec"]["disableSemanticAddOn"] is False
    assert payload["searchAddonSpec"]["disableGenerativeAnswerAddOn"] is False
    # relevanceFilterSpec MUST wrap RelevanceThresholdSpec messages, never bare floats!
    assert payload["relevanceFilterSpec"] == {
        "keywordSearchThreshold": {"relevanceThreshold": "LOW"},
        "semanticSearchThreshold": {"semanticRelevanceThreshold": 0.25},
    }

    # Multi-DataStore blended searches reject searchAddonSpec and queryExpansionSpec.
    with pytest.raises(ValueError, match="searchAddonSpec"):
        build_search_payload(
            SearchRequestOptions(
                query="test", is_multi_datastore_engine=True, enable_search_addon_spec=True
            )
        )
    with pytest.raises(ValueError, match="queryExpansionSpec"):
        build_search_payload(
            SearchRequestOptions(
                query="test", is_multi_datastore_engine=True, enable_query_expansion=True
            )
        )


def test_answer_payload_wire_contract_top_level_grounding_and_streaming_rephrase_cap() -> None:
    entry = build_unstructured_search_result_entry(
        document_name="projects/123/locations/global/collections/default_collection/dataStores/ds/branches/0/documents/d1",
        uri="https://example.com/policy",
        title="Archive Policy",
        extractive_segments=["Retain digital masters for 7 years."],
    )
    payload = build_answer_payload(
        query="summarize archival retention rules",
        answer_language_code="fr",
        search_result_entries=[entry],
        grounding_level=GroundingFilteringLevel.HIGH,
        streaming=True,
        max_rephrase_steps=1,
    )
    # B1: groundingSpec MUST be top-level, NOT inside answerGenerationSpec!
    assert "groundingSpec" not in payload["answerGenerationSpec"]
    assert payload["groundingSpec"] == {
        "includeGroundingSupports": True,
        "filteringLevel": "FILTERING_LEVEL_HIGH",
    }
    assert payload["safetySpec"] == {"enable": True}
    assert payload["answerGenerationSpec"]["answerLanguageCode"] == "fr"
    assert "unstructuredDocumentInfo" in payload["searchSpec"]["searchResultList"]["searchResults"][0]

    # B4: bare {"document": ...} must be rejected.
    with pytest.raises(ValueError, match="unstructuredDocumentInfo"):
        build_answer_payload(query="test", search_result_entries=[{"document": "projects/123/..."}])

    # M2: :streamAnswer rejects maxRephraseSteps > 1.
    with pytest.raises(ValueError, match="StreamAnswerQuery"):
        build_answer_payload(query="test", streaming=True, max_rephrase_steps=2)


def test_utf8_byte_citations_unstructured_refs_and_real_answer_state() -> None:
    # Multibyte character 'é' is 2 UTF-8 bytes; startIndex/endIndex arrive as strings in REST JSON!
    text = "Café retention is 7 years."
    assert slice_utf8_bytes(text, 0, 5) == "Café"

    parsed = parse_answer_citations(
        {
            "answer": {
                "state": "SUCCEEDED",
                "answerText": text,
                "groundingScore": 0.94,
                "references": [
                    {
                        "unstructuredDocumentInfo": {
                            "title": "Editorial Policy",
                            "uri": "https://example.com/editorial",
                            "chunkContents": [{"content": "Café retention is 7 years."}],
                        }
                    }
                ],
                "citations": [{"endIndex": "5", "sources": [{"referenceId": "0"}, {"referenceId": ""}]}],
                "groundingSupports": [
                    {"startIndex": "0", "endIndex": "27", "groundingScore": 0.95, "sources": [{"referenceId": "0"}]}
                ],
            }
        }
    )
    assert parsed["citations"][0]["cited_text"] == "Café"
    assert parsed["citations"][0]["sources"][0]["title"] == "Editorial Policy"
    assert len(parsed["grounding_supports"]) == 1

    # Real Answer.State for skipped answers is SUCCEEDED with non-empty answerSkippedReasons!
    skipped = parse_answer_citations(
        {"answer": {"state": "SUCCEEDED", "answerText": "", "answerSkippedReasons": ["LOW_GROUNDED_ANSWER"]}}
    )
    assert skipped["fallback"] is not None
    assert skipped["fallback"].ui_action == "show_fallback_notice"

    # Inline :search summaryWithMetadata parsing:
    # - slices `summaryWithMetadata.summary` (NOT `summaryText` containing `[1]` markers)
    # - defaults omitted proto3 `referenceIndex: 0` to 0
    # - prefers `r["uri"]` over `r["document"]`
    s_parsed = parse_search_summary_citations(
        {
            "summary": {
                "summaryText": "Retain [1] for 7 years.",
                "summaryWithMetadata": {
                    "summary": "Retain for 7 years.",
                    "references": [
                        {
                            "title": "Policy",
                            "uri": "https://example.org/policy",
                            "document": "projects/1/doc/1",
                        }
                    ],
                    "citationMetadata": {
                        "citations": [
                            {"startIndex": "0", "endIndex": "19", "sources": [{}]}  # proto3 omits referenceIndex: 0
                        ]
                    },
                },
            }
        }
    )
    assert s_parsed["citations"][0]["cited_text"] == "Retain for 7 years."
    assert s_parsed["citations"][0]["sources"][0]["reference_index"] == 0
    assert s_parsed["citations"][0]["sources"][0]["uri"] == "https://example.org/policy"


def test_exhaustive_skipped_reason_policy_and_priority() -> None:
    expected = {
        "ADVERSARIAL_QUERY_IGNORED",
        "NON_SUMMARY_SEEKING_QUERY_IGNORED",
        "NON_ANSWER_SEEKING_QUERY_IGNORED",
        "OUT_OF_DOMAIN_QUERY_IGNORED",
        "POTENTIAL_POLICY_VIOLATION",
        "LLM_ADDON_NOT_ENABLED",
        "NO_RELEVANT_CONTENT",
        "JAIL_BREAKING_QUERY_IGNORED",
        "CUSTOMER_POLICY_VIOLATION",
        "NON_SUMMARY_SEEKING_QUERY_IGNORED_V2",
        "NON_ANSWER_SEEKING_QUERY_IGNORED_V2",
        "TIME_OUT",
        "LOW_GROUNDED_ANSWER",
        "USER_DEFINED_CLASSIFICATION_QUERY_IGNORED",
        "UNHELPFUL_ANSWER",
    }
    assert expected.issubset(SKIPPED_REASON_POLICY.keys())
    assert resolve_skipped_reasons(["NO_RELEVANT_CONTENT", "LLM_ADDON_NOT_ENABLED"]).ui_action == "alert_ops"


@pytest.mark.asyncio
async def test_decoupled_two_step_and_stream_answer() -> None:
    cfg = AgentSearchOverviewConfig(project_id="demo-project", engine_id="media-engine")
    calls: list[tuple[str, dict]] = []

    async def fake_post(url: str, payload: dict) -> dict:
        calls.append((url, payload))
        if url.endswith(":search"):
            return {
                "sessionInfo": {"name": "projects/demo/sessions/s42", "queryId": "q99"},
                "results": [
                    {
                        "id": "doc-1",
                        "document": {
                            "name": "projects/demo/dataStores/ds/branches/0/documents/doc-1",
                            "derivedStructData": {
                                "title": "Archive Standards",
                                "link": "https://example.com/archive",
                                "extractive_segments": [{"content": "Retain for 7 years.", "relevanceScore": 0.94}],
                            },
                        },
                        "rankSignals": {"defaultRank": 1.0, "semanticSimilarityScore": 0.91},
                    }
                ],
            }
        return {"answer": {"state": "SUCCEEDED", "answerText": "7 years.", "groundingScore": 0.96}}

    async def fake_stream(url: str, payload: dict):
        calls.append((url, payload))
        yield '[{"answer":{"state":"IN_PROGRESS","answerText":"7 "}},'
        yield '{"answer":{"state":"SUCCEEDED","answerText":"7 years.","groundingScore":0.96}}]'

    async with SearchAndOverviewClient(cfg, post_fn=fake_post, stream_fn=fake_stream) as client:
        step1 = await client.search_step1("retention period?")
        assert step1["session"] == "projects/demo/sessions/s42"
        assert calls[0][1]["searchAddonSpec"]["disableGenerativeAnswerAddOn"] is True
        assert calls[0][1]["sessionSpec"]["searchResultPersistenceCount"] == 5

        ans = await client.answer_step2(step1, answer_language_code="en")
        assert ans["grounding_score"] == 0.96
        assert calls[1][1]["groundingSpec"]["filteringLevel"] == "FILTERING_LEVEL_HIGH"

        frames = [f async for f in client.stream_answer_step2(step1, answer_language_code="en")]
        assert len(frames) == 2
        assert frames[-1]["answer_text"] == "7 years."

    # Verify suppress_search_llm_billing_on_session=False does not emit searchAddonSpec unnecessarily
    no_suppress = build_search_payload(
        SearchRequestOptions(
            query="retention",
            session_resource=cfg.auto_session_resource,
            suppress_search_llm_billing_on_session=False,
        )
    )
    assert "searchAddonSpec" not in no_suppress

    # Verify truncated :streamAnswer JSON raises ValueError & mid-stream error frame raises RuntimeError
    async def truncated_stream(url: str, payload: dict):
        yield '[{"answer":{"state":"IN_PROGRESS","answerText":"cut off"}}'

    async def error_stream(url: str, payload: dict):
        yield '[{"error":{"code":503,"message":"unavailable"}}]'

    async with SearchAndOverviewClient(cfg, post_fn=fake_post, stream_fn=truncated_stream) as bad_c:
        with pytest.raises(ValueError, match="Truncated"):
            _ = [f async for f in bad_c.stream_answer_step2(step1)]

    async with SearchAndOverviewClient(cfg, post_fn=fake_post, stream_fn=error_stream) as err_c:
        with pytest.raises(RuntimeError, match="mid-stream error"):
            _ = [f async for f in err_c.stream_answer_step2(step1)]

    assert choose_overview_architecture(needs_multi_tool_actions=True).backend == "adk_plus_gemini"
