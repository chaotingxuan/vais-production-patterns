"""Unit tests for the Multilingual Dual-Mode Fanout Gateway, provisioning, and RRF fusion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import GatewayConfig
from src.gateway import GatewayQuery, MultilingualSearchGateway, build_search_payload
from src.provision_datastores import build_datastore_body, build_engine_body, provision
from src.rrf import RankedDocument, reciprocal_rank_fusion


def _make_config() -> GatewayConfig:
    return GatewayConfig(
        project_id="demo-project",
        project_number="987654321000",
        engine_id="demo-engine",
    )


def test_config_enforces_numeric_project_number_and_underscore_locales() -> None:
    cfg = _make_config()
    assert cfg.datastore_resource("library-ds-es").startswith("projects/987654321000/")
    assert cfg.primary_datastore_id("es_MX") == "library-ds-es"
    assert cfg.primary_datastore_id("zh_CN") == "library-ds-zh"
    assert cfg.primary_datastore_id("pt-BR") == "library-ds-other"

    with pytest.raises(ValueError, match="numeric GCP project number"):
        GatewayConfig(project_id="demo-project", project_number="demo-project")


@pytest.mark.asyncio
async def test_mode1_in_language_prunes_to_single_datastore() -> None:
    cfg = _make_config()
    captured_payloads: list[dict] = []

    async def fake_transport(payload: dict) -> dict:
        captured_payloads.append(payload)
        return {
            "results": [
                {
                    "id": "book-es-001",
                    "document": {
                        "name": f"{cfg.datastore_resource('library-ds-es')}/branches/default_branch/documents/book-es-001",
                        "structData": {
                            "title": "Fiabilidad en Sistemas Distribuidos Modernos",
                            "language_code": "es",
                            "author": "C. Morales",
                        },
                    },
                }
            ]
        }

    gw = MultilingualSearchGateway(cfg, transport=fake_transport)
    resp = await gw.search(
        GatewayQuery(
            query="fiabilidad sistemas distribuidos",
            user_language="es_MX",
            cross_lingual=False,
            order_by="pages desc",
        )
    )

    assert resp.mode == "in_language_precision"
    assert resp.total_api_calls == 1
    assert resp.primary_datastore == "library-ds-es"
    assert len(captured_payloads) == 1
    assert captured_payloads[0]["languageCode"] == "es-MX"
    assert captured_payloads[0]["dataStoreSpecs"][0]["dataStore"].startswith("projects/987654321000/")
    assert captured_payloads[0]["orderBy"] == "pages desc"
    assert captured_payloads[0]["queryExpansionSpec"] == {"condition": "AUTO"}


@pytest.mark.asyncio
async def test_mode2_cross_lingual_isolates_streams_and_preserves_shared_isbn_editions() -> None:
    cfg = _make_config()
    captured_payloads: list[dict] = []

    async def fake_transport(payload: dict) -> dict:
        captured_payloads.append(payload)
        ds_specs = payload["dataStoreSpecs"]
        if len(ds_specs) == 1 and ds_specs[0]["dataStore"].endswith("/library-ds-en"):
            return {
                "results": [
                    {
                        "id": "shared-isbn-001",
                        "document": {
                            "name": f"{cfg.datastore_resource('library-ds-en')}/branches/default_branch/documents/shared-isbn-001",
                            "structData": {"title": "Designing Reliable Systems", "language_code": "en"},
                        },
                    }
                ]
            }
        # Same doc_id ("shared-isbn-001") in Spanish DataStore must NOT collide with English edition!
        return {
            "results": [
                {
                    "id": "shared-isbn-001",
                    "document": {
                        "name": f"{cfg.datastore_resource('library-ds-es')}/branches/default_branch/documents/shared-isbn-001",
                        "structData": {"title": "Diseño de Sistemas Fiables", "language_code": "es"},
                    },
                }
            ]
        }

    gw = MultilingualSearchGateway(cfg, transport=fake_transport)
    resp = await gw.search(
        GatewayQuery(
            query="distributed systems reliability",
            user_language="en-US",
            cross_lingual=True,
            merge_mode="rrf",
            native_weight=1.0,
            international_weight=0.9,
        )
    )

    assert resp.mode == "cross_lingual_dual_fanout"
    assert resp.total_api_calls == 2
    assert resp.degraded is False
    # Both language editions with identical doc_id survive RRF via unique document.name keys (M6)!
    assert len(resp.blended_results) == 2
    assert {r["language_code"] for r in resp.blended_results} == {"en", "es"}


@pytest.mark.asyncio
async def test_mode2_rejects_order_by_with_rrf_and_degrades_gracefully_on_query_b_failure() -> None:
    cfg = _make_config()

    async def flaky_intl_transport(payload: dict) -> dict:
        if len(payload["dataStoreSpecs"]) > 1:
            raise TimeoutError("Query B timed out")
        return {
            "results": [
                {
                    "id": "book-en-001",
                    "document": {
                        "name": f"{cfg.datastore_resource('library-ds-en')}/branches/default_branch/documents/book-en-001",
                        "structData": {"title": "Distributed Systems", "language_code": "en"},
                    },
                }
            ]
        }

    gw = MultilingualSearchGateway(cfg, transport=flaky_intl_transport)

    # M3: order_by + merge_mode="rrf" rejected
    with pytest.raises(ValueError, match="Cannot combine `order_by` with `merge_mode='rrf'`"):
        await gw.search(
            GatewayQuery(
                query="distributed systems",
                user_language="en",
                cross_lingual=True,
                merge_mode="rrf",
                order_by="pages desc",
            )
        )

    # M5: Query B timeout degrades gracefully to Query A native hits
    resp = await gw.search(
        GatewayQuery(
            query="distributed systems",
            user_language="en",
            cross_lingual=True,
            merge_mode="separated",
        )
    )
    assert resp.degraded is True
    assert len(resp.native_results) == 1
    assert resp.international_results == []
    assert any("Query B failed" in w for w in resp.warnings)


def test_rrf_deduplicates_within_stream_keeping_best_rank() -> None:
    streams = {
        "native": [
            RankedDocument("a", "A", "en", "native", 1, {}, doc_key="ds-en:a", datastore_id="ds-en"),
            RankedDocument("a", "A-dup", "en", "native", 5, {}, doc_key="ds-en:a", datastore_id="ds-en"),
            RankedDocument("b", "B", "en", "native", 2, {}, doc_key="ds-en:b", datastore_id="ds-en"),
        ],
        "international": [
            RankedDocument("c", "C", "es", "international", 1, {}, doc_key="ds-es:c", datastore_id="ds-es"),
        ],
    }
    fused = reciprocal_rank_fusion(streams, k=60, stream_weights={"native": 1.0, "international": 1.0})
    # 'a' is NOT double-counted: score(a) == score(c) == 1/61
    assert fused[0].rrf_score == fused[1].rrf_score == round(1.0 / 61.0, 6)
    assert [d.doc_id for d in fused] == ["a", "c", "b"]


def test_provisioning_uses_v1beta_no_content_default_and_multilingual_en_slot() -> None:
    cfg = _make_config()
    plan = provision(cfg, apply=False)
    ds_steps = [s for s in plan if s["step_type"] == "create_datastore"]
    eng_step = next(s for s in plan if s["step_type"] == "create_engine")

    # B1: CreateDataStore uses /v1beta/; CreateEngine stays on /v1/
    assert all("/v1beta/" in s["url"] for s in ds_steps)
    assert "/v1/" in eng_step["url"]
    assert eng_step["body"]["industryVertical"] == "GENERIC"
    assert "searchAddOns" not in eng_step["body"]["searchEngineConfig"]

    # B2: Default NO_CONTENT matches data/synthetic_catalog.jsonl (no content field)
    catalog_path = Path(__file__).resolve().parent.parent / "data" / "synthetic_catalog.jsonl"
    rows = [json.loads(line) for line in catalog_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 5 and all("structData" in r and "content" not in r for r in rows)

    es_body = build_datastore_body("library-ds-es", "es")
    assert es_body["contentConfig"] == "NO_CONTENT"
    assert "documentProcessingConfig" not in es_body
    assert es_body["languageInfo"] == {"languageCode": "es"}

    # B3: library-ds-en omits languageInfo by default to keep multilingual embedding slot for non-EN -> EN Mode 2
    en_multi = build_datastore_body("library-ds-en", "en", english_multilingual_embeddings=True)
    assert "languageInfo" not in en_multi
    en_mono = build_datastore_body("library-ds-en", "en", english_multilingual_embeddings=False)
    assert en_mono["languageInfo"] == {"languageCode": "en"}

    # CONTENT_REQUIRED mode attaches layoutBasedChunkingConfig
    pdf_body = build_datastore_body("library-ds-es", "es", content_config="CONTENT_REQUIRED")
    assert pdf_body["contentConfig"] == "CONTENT_REQUIRED"
    assert "documentProcessingConfig" in pdf_body


def test_payload_rejects_over_50_datastores() -> None:
    cfg = _make_config()
    req = GatewayQuery(query="test", user_language="en")
    with pytest.raises(ValueError):
        build_search_payload(
            cfg,
            req,
            [f"ds-{i}" for i in range(51)],
            include_single_store_features=False,
        )
