"""Shared Discovery Engine v1 / v1beta wire-contract tests across all 5 modules.

Validates every generated REST JSON payload against strict structural contracts AND—when
`google-cloud-discoveryengine` is installed—parses every payload through official protobuf
descriptors via `google.protobuf.json_format.ParseDict(..., ignore_unknown_fields=False)`
so mis-nested fields, unknown keys, or invalid enum names fail CI immediately.

Set `STRICT_PROTO_CONTRACTS=1` in CI (after `pip install -r requirements-dev.txt`) so
missing protobuf packages fail the test suite instead of falling back to structural checks.
"""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _reset_src_modules() -> None:
    for k in list(sys.modules):
        if k == "src" or k.startswith("src."):
            del sys.modules[k]


def _maybe_proto_parse(payload: dict[str, Any], api_version: str, message_name: str) -> None:
    """Parse payload through official Discovery Engine protobuf descriptors when installed."""
    try:
        from google.protobuf import json_format  # type: ignore[import-not-found]
        if api_version == "v1":
            from google.cloud import discoveryengine_v1 as de  # type: ignore[import-not-found]
        else:
            from google.cloud import discoveryengine_v1beta as de  # type: ignore[import-not-found]
    except ImportError as exc:
        if os.environ.get("STRICT_PROTO_CONTRACTS") == "1":
            raise RuntimeError(
                "STRICT_PROTO_CONTRACTS=1 requires `google-cloud-discoveryengine` "
                "(install via `pip install -r requirements-dev.txt`)."
            ) from exc
        return

    cls = getattr(de, message_name)
    msg = cls()._pb
    json_format.ParseDict(payload, msg, ignore_unknown_fields=False)


def test_part1_search_and_answer_wire_contracts() -> None:
    _reset_src_modules()
    sys.path.insert(0, str(REPO_ROOT / "01-search-and-ai-overview"))
    try:
        from src.config import AgentSearchOverviewConfig  # type: ignore[import-not-found]
        from src.specs import (  # type: ignore[import-not-found]
            GroundingFilteringLevel,
            RelevanceThreshold,
            RelevanceThresholdSpec,
            SearchRequestOptions,
            build_answer_payload,
            build_search_payload,
            build_unstructured_search_result_entry,
        )

        cfg = AgentSearchOverviewConfig(project_id="demo-proj")
        search_payload = build_search_payload(
            SearchRequestOptions(
                query="hospital discharge instructions",
                session_resource=cfg.auto_session_resource,
                enable_search_addon_spec=True,
                relevance_threshold=RelevanceThreshold.MEDIUM,
                keyword_threshold_spec=RelevanceThresholdSpec(semantic_relevance_threshold=0.25),
                semantic_threshold_spec=RelevanceThresholdSpec(relevance_threshold=RelevanceThreshold.LOW),
                include_extractive_content=True,
            )
        )
        rfs = search_payload["relevanceFilterSpec"]
        assert isinstance(rfs["keywordSearchThreshold"], dict)
        assert isinstance(rfs["semanticSearchThreshold"], dict)
        assert "semanticRelevanceThreshold" in rfs["keywordSearchThreshold"]
        assert search_payload["searchAddonSpec"]["disableGenerativeAnswerAddOn"] is True
        _maybe_proto_parse(search_payload, "v1", "SearchRequest")

        ans_payload = build_answer_payload(
            query="hospital discharge instructions",
            session="projects/demo-proj/locations/global/collections/default_collection/engines/e/sessions/s1",
            query_id="q1",
            grounding_level=GroundingFilteringLevel.HIGH,
        )
        assert "groundingSpec" in ans_payload
        assert "groundingSpec" not in ans_payload["answerGenerationSpec"]
        assert ans_payload["groundingSpec"]["filteringLevel"] == "FILTERING_LEVEL_HIGH"
        _maybe_proto_parse(ans_payload, "v1", "AnswerQueryRequest")

        entry = build_unstructured_search_result_entry(
            document_name="projects/p/locations/global/collections/default_collection/dataStores/d/branches/0/documents/1",
            title="Discharge Guide",
            uri="https://example.org/guide",
            extractive_segments=["Take medication twice daily."],
        )
        fallback_ans = build_answer_payload(
            query="discharge instructions",
            search_result_entries=[entry],
            grounding_level=GroundingFilteringLevel.LOW,
        )
        sr = fallback_ans["searchSpec"]["searchResultList"]["searchResults"][0]
        assert "document" not in sr
        assert "unstructuredDocumentInfo" in sr
        assert sr["unstructuredDocumentInfo"]["extractiveSegments"]
        _maybe_proto_parse(fallback_ans, "v1", "AnswerQueryRequest")
    finally:
        sys.path.remove(str(REPO_ROOT / "01-search-and-ai-overview"))


def test_part2_ingestion_and_schema_wire_contracts() -> None:
    _reset_src_modules()
    sys.path.insert(0, str(REPO_ROOT / "02-hybrid-ingestion-pipeline"))
    try:
        from src.batch_planner import (  # type: ignore[import-not-found]
            GIB,
            BigQueryBatchSpec,
            GcsBatchSpec,
            validate_and_build_bq_import,
            validate_and_build_gcs_import,
        )
        from src.config import IngestionConfig  # type: ignore[import-not-found]
        from src.schema_migration import REQUIRED_JSON_SCHEMA_DRAFT, plan_schema_type_change  # type: ignore[import-not-found]
        from src.streaming_writer import ALLOWED_DOCUMENT_UPDATE_MASK_PATHS, build_update_document_request  # type: ignore[import-not-found]

        cfg = IngestionConfig(project_id="demo-proj")
        gcs_imp = validate_and_build_gcs_import(
            GcsBatchSpec(input_uris=["gs://b/data-*.jsonl"], file_count=10, max_single_file_bytes=GIB)
        )
        _maybe_proto_parse(gcs_imp, "v1", "ImportDocumentsRequest")

        # BigQuery custom schema with partitionDate + idField
        bq_imp = validate_and_build_bq_import(
            BigQueryBatchSpec(
                project_id="p",
                dataset_id="d",
                table_id="t",
                table_bytes=GIB,
                data_schema="custom",
                partition_date={"year": 2026, "month": 12, "day": 30},
                id_field="doc_id",
            )
        )
        assert bq_imp["bigquerySource"]["partitionDate"] == {"year": 2026, "month": 12, "day": 30}
        assert bq_imp["idField"] == "doc_id"
        _maybe_proto_parse(bq_imp, "v1", "ImportDocumentsRequest")

        # UpdateDocument body + top-level updateMask
        patch_req = build_update_document_request(
            document_url=cfg.document_url("doc-1"),
            document_body={"id": "doc-1", "structData": {"title": "OK"}},
            allow_missing=False,
            update_mask=["structData"],
        )
        assert patch_req["params"]["updateMask"] in ALLOWED_DOCUMENT_UPDATE_MASK_PATHS
        _maybe_proto_parse(patch_req["body"], "v1", "Document")

        # PurgeDocuments + CreateSchema payloads
        plan = plan_schema_type_change(
            cfg,
            field_name="duration_seconds",
            old_type="string",
            new_type="integer",
            new_schema={
                "$schema": REQUIRED_JSON_SCHEMA_DRAFT,
                "type": "object",
                "properties": {"duration_seconds": {"type": "integer"}},
            },
            reimport_gcs_uris=["gs://b/catalog.jsonl"],
        )
        purge_step = next(s for s in plan.steps if s["action"] == "PurgeDocuments")
        assert purge_step["body"] == {"filter": "*", "force": True}
        _maybe_proto_parse(purge_step["body"], "v1", "PurgeDocumentsRequest")

        create_schema_step = next(s for s in plan.steps if s["action"] == "CreateSchema")
        assert create_schema_step["body"]["structSchema"]["$schema"] == REQUIRED_JSON_SCHEMA_DRAFT
        assert create_schema_step["body"]["structSchema"]["type"] == "object"
        _maybe_proto_parse(create_schema_step["body"], "v1", "Schema")
    finally:
        sys.path.remove(str(REPO_ROOT / "02-hybrid-ingestion-pipeline"))


def test_part3_proxy_search_and_summary_wire_contracts() -> None:
    _reset_src_modules()
    sys.path.insert(0, str(REPO_ROOT / "03-production-proxy-dual-cache"))
    try:
        from fastapi.testclient import TestClient  # type: ignore[import-not-found]
        from src.app import create_app  # type: ignore[import-not-found]
        from src.cache import DualCacheStore, InMemoryTTLCache  # type: ignore[import-not-found]
        from src.config import ProxyConfig  # type: ignore[import-not-found]

        captured: list[dict[str, Any]] = []

        async def capture_transport(payload: dict[str, Any]) -> dict[str, Any]:
            captured.append(payload)
            return {
                "results": [{"id": "evt-1"}],
                "summary": {"summaryText": "Summary"},
            }

        cfg = ProxyConfig(
            project_id="demo-proj",
            cursor_secret_b64=base64.urlsafe_b64encode(b"K" * 32).decode("ascii"),
        )
        client = TestClient(
            create_app(cfg, dual_cache=DualCacheStore(InMemoryTTLCache()), transport=capture_transport)
        )
        r = client.get("/v1/catalog/events?q=best+jazz+in+austin&city=Austin&include_summary=true")
        assert r.status_code == 200
        assert len(captured) == 1
        req = captured[0]
        assert "contentSearchSpec" in req and "summarySpec" in req["contentSearchSpec"]
        assert "session" not in req  # session and summarySpec are mutually exclusive
        assert req["searchAddonSpec"]["disableGenerativeAnswerAddOn"] is False
        _maybe_proto_parse(req, "v1", "SearchRequest")
    finally:
        sys.path.remove(str(REPO_ROOT / "03-production-proxy-dual-cache"))


def test_part4_formula_and_part5_v1beta_wire_contracts() -> None:
    _reset_src_modules()
    sys.path.insert(0, str(REPO_ROOT / "04-test-driven-agent-search"))
    try:
        from src.formula_guard import build_formula_search_fields  # type: ignore[import-not-found]

        formula_fields = build_formula_search_fields(
            "1.0 * rr(-1.0 * default_rank, 2.0) + 0.05 * fill_nan(c.popularity_score, 0.0)"
        )
        assert formula_fields["rankingExpressionBackend"] == "RANK_BY_FORMULA"
        _maybe_proto_parse({"query": "jazz", **formula_fields}, "v1", "SearchRequest")
    finally:
        sys.path.remove(str(REPO_ROOT / "04-test-driven-agent-search"))

    _reset_src_modules()
    sys.path.insert(0, str(REPO_ROOT / "05-multilingual-fanout-gateway"))
    try:
        from src.config import GatewayConfig  # type: ignore[import-not-found]
        from src.gateway import GatewayQuery, build_search_payload  # type: ignore[import-not-found]
        from src.provision_datastores import build_datastore_body, provision  # type: ignore[import-not-found]

        cfg = GatewayConfig(project_id="demo-proj", project_number="123456789012")
        plan = provision(cfg, apply=False)
        for step in plan:
            if step["step_type"] == "create_datastore":
                assert "/v1beta/" in step["url"]
                _maybe_proto_parse(step["body"], "v1beta", "DataStore")
            else:
                assert "/v1/" in step["url"]
                _maybe_proto_parse(step["body"], "v1", "Engine")

        # Also validate CONTENT_REQUIRED DataStore with layoutBasedChunkingConfig
        content_req_ds = build_datastore_body("library-ds-es", "es", content_config="CONTENT_REQUIRED")
        assert content_req_ds["contentConfig"] == "CONTENT_REQUIRED"
        assert "layoutBasedChunkingConfig" in content_req_ds["documentProcessingConfig"]["chunkingConfig"]
        _maybe_proto_parse(content_req_ds, "v1beta", "DataStore")

        search_req = build_search_payload(
            cfg,
            GatewayQuery(query="distributed systems", user_language="es-MX"),
            ["library-ds-es"],
            include_single_store_features=True,
        )
        assert search_req["dataStoreSpecs"][0]["dataStore"].startswith("projects/123456789012/")
        _maybe_proto_parse(search_req, "v1", "SearchRequest")
    finally:
        sys.path.remove(str(REPO_ROOT / "05-multilingual-fanout-gateway"))
