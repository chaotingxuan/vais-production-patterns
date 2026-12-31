"""Unit tests for Part 3 Production Proxy: AEAD pagination, filter escaping, async dual-cache, CDC, and FinOps."""

from __future__ import annotations

import asyncio
import base64
import os
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from src.app import create_app, escape_filter_literal
from src.cache import DualCacheStore, InMemoryTTLCache, strip_attribution_token
from src.cdc_consumer import CatalogCDCEvent, process_cdc_event
from src.config import ProxyConfig
from src.finops import QueryIntentClass, build_search_addon_spec, classify_query_intent
from src.pagination import StatelessCursorCodec, resolve_pagination


def _test_config() -> ProxyConfig:
    key = base64.urlsafe_b64encode(b"A" * 32).decode("ascii")
    return ProxyConfig(project_id="demo-project", cursor_secret_b64=key, max_reranked_offset=400)


def test_config_fails_fast_without_cursor_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROXY_CURSOR_SECRET_B64", raising=False)
    monkeypatch.delenv("PROXY_ALLOW_DEV_KEY", raising=False)
    with pytest.raises(RuntimeError, match="PROXY_CURSOR_SECRET_B64 is required"):
        ProxyConfig.from_env()
    # Explicit dev opt-in still works for local development
    dev_cfg = ProxyConfig.from_env(allow_dev_default_key=True)
    assert len(dev_cfg.cursor_key_bytes) == 32
    assert dev_cfg.max_reranked_offset == 400


def test_escape_filter_literal_blocks_filter_injection() -> None:
    attack = 'Austin") OR entity_type: ANY("internal'
    escaped = escape_filter_literal(attack)
    assert escaped == 'Austin\\") OR entity_type: ANY(\\"internal'
    assert escape_filter_literal("New\\York\n") == "New\\\\York"


def test_aead_cursor_binds_query_params_page_and_ttl() -> None:
    codec = StatelessCursorCodec(b"B" * 32, ttl_seconds=3600)
    params = {"q": "rock concert", "city": "Austin", "size": 20, "personalized": False}
    token = codec.encode("SEARCH_TOKEN_P1", params, target_page=1, now_epoch=1_700_000_000)

    # Valid decode with identical params + matching expected_page=1 within TTL
    decoded = codec.decode_and_verify(token, params, expected_page=1, now_epoch=1_700_001_000)
    assert decoded is not None
    assert decoded.agent_search_page_token == "SEARCH_TOKEN_P1"
    assert decoded.target_page == 1

    # Replaying Page 1 token on Page 5 MUST reject (prevents page-number mismatch)
    assert codec.decode_and_verify(token, params, expected_page=5, now_epoch=1_700_001_000) is None

    # Flipping personalized flag MUST reject
    assert (
        codec.decode_and_verify(
            token, {**params, "personalized": True}, expected_page=1, now_epoch=1_700_001_000
        )
        is None
    )

    # Parameter drift (user changes city) must reject cursor
    mutated = {**params, "city": "Chicago"}
    assert codec.decode_and_verify(token, mutated, expected_page=1, now_epoch=1_700_001_000) is None

    # Expired cursor (> TTL) must reject
    assert codec.decode_and_verify(token, params, expected_page=1, now_epoch=1_700_004_000) is None

    # Tampered ciphertext must reject
    assert codec.decode_and_verify(token[:-4] + "ZZZZ", params, expected_page=1, now_epoch=1_700_001_000) is None


def test_pagination_guards_structured_400_reranker_cliff_and_falls_back_on_drift() -> None:
    codec = StatelessCursorCodec(b"C" * 32)
    params = {"q": "jazz", "size": 20, "personalized": False}
    token = codec.encode("SEARCH_TOKEN_P1", params, target_page=1)

    fields, strategy = resolve_pagination(
        page=1, size=20, encoded_cursor=token, bound_params=params, codec=codec, max_reranked_offset=400
    )
    assert strategy == "page_token"
    assert fields == {"pageSize": 20, "pageToken": "SEARCH_TOKEN_P1"}

    # Mismatched page number falls back cleanly to offset
    fields_bad_page, strat_bad_page = resolve_pagination(
        page=5, size=20, encoded_cursor=token, bound_params=params, codec=codec, max_reranked_offset=400
    )
    assert strat_bad_page == "offset_fallback_invalid_cursor"
    assert fields_bad_page == {"pageSize": 20, "offset": 100}

    # Crossing offset=400 Structured Search reranker cliff raises ValueError
    with pytest.raises(ValueError, match="reranker cliff"):
        resolve_pagination(
            page=20, size=20, encoded_cursor=None, bound_params=params, codec=codec, max_reranked_offset=400
        )


def test_finops_search_addon_spec_and_server_side_intent_rules() -> None:
    assert classify_query_intent("jazz", is_typeahead=True) == QueryIntentClass.TYPEAHEAD
    assert classify_query_intent("jazz") == QueryIntentClass.EXACT_LOOKUP
    assert classify_query_intent("best live jazz concerts this weekend") == QueryIntentClass.DISCOVERY
    assert classify_query_intent("jazz", include_summary=True) == QueryIntentClass.CONVERSATIONAL

    # Typeahead disables semantic, p13n, and generative answers
    d_ta = build_search_addon_spec(QueryIntentClass.TYPEAHEAD, personalized=True)
    assert d_ta.search_addon_spec == {
        "disableSemanticAddOn": True,
        "disableKpiPersonalizationAddOn": True,
        "disableGenerativeAnswerAddOn": True,
    }
    assert not (d_ta.billed_semantic or d_ta.billed_kpi_p13n or d_ta.billed_generative_answer)

    # CONVERSATIONAL without summarySpec or session does NOT bill generative answer add-on
    d_conv_no_summary = build_search_addon_spec(
        QueryIntentClass.CONVERSATIONAL, request_summary=False, has_session=False
    )
    assert d_conv_no_summary.billed_generative_answer is False
    assert d_conv_no_summary.billed_semantic is True

    # Generative answer with summarySpec forces semantic billing
    d_gen = build_search_addon_spec(QueryIntentClass.EXACT_LOOKUP, request_summary=True)
    assert d_gen.billed_generative_answer is True
    assert d_gen.billed_semantic is True
    assert d_gen.search_addon_spec["disableSemanticAddOn"] is False

    # Passing session alone with disableGenerativeAnswerAddOn=True does not bill generative
    d_sess = build_search_addon_spec(QueryIntentClass.EXACT_LOOKUP, has_session=True)
    assert d_sess.search_addon_spec["disableGenerativeAnswerAddOn"] is True
    assert d_sess.billed_generative_answer is False

    # Passing BOTH summarySpec and session is forbidden (INVALID_ARGUMENT on Discovery Engine v1)
    with pytest.raises(ValueError, match="forbids setting both"):
        build_search_addon_spec(QueryIntentClass.CONVERSATIONAL, request_summary=True, has_session=True)


@pytest.mark.asyncio
async def test_async_cache_strips_attribution_token_reads_through_and_enforces_cas() -> None:
    loaded_from_db: list[list[str]] = []

    async def db_loader(missing_ids: list[str]) -> dict[str, dict]:
        loaded_from_db.append(missing_ids)
        return {
            doc_id: {"id": "spoofed", "rank": 999, "min_price_usd": 55.0, "status": "on_sale", "updated_at": 100}
            for doc_id in missing_ids
        }

    backend = InMemoryTTLCache()
    cache = DualCacheStore(backend, catalog_loader=db_loader)
    raw = {"results": [{"id": "evt-1"}], "attributionToken": "SECRET_USER0_TOKEN"}

    await cache.put_cached_search("events", {"q": "rock"}, raw, personalized=False)
    hit = await cache.get_cached_search("events", {"q": "rock"}, personalized=False)
    assert hit is not None
    assert "attributionToken" not in hit
    assert raw["attributionToken"] == "SECRET_USER0_TOKEN"
    assert await cache.get_cached_search("events", {"q": "rock"}, personalized=True) is None
    assert "attributionToken" not in strip_attribution_token(raw)

    # Corrupt JSON in Redis fails open as cache miss rather than raising 500
    await backend.set("catalog:live:evt-corrupt", "{bad-json")
    hydrated_corrupt = await cache.hydrate_ranked_ids(["evt-corrupt"])
    assert hydrated_corrupt[0]["id"] == "evt-corrupt"
    assert hydrated_corrupt[0]["rank"] == 1
    assert hydrated_corrupt[0]["min_price_usd"] == 55.0

    # Read-through hydration on Plane 1 miss preserves canonical id & rank
    hydrated = await cache.hydrate_ranked_ids(["evt-missing"])
    assert loaded_from_db[-1] == ["evt-missing"]
    assert hydrated[0]["id"] == "evt-missing"
    assert hydrated[0]["rank"] == 1

    # Atomic monotonic updated_at CAS rejects stale out-of-order retry
    assert await cache.upsert_live_item("evt-1", {"status": "sold_out", "updated_at": 200}) is True
    assert await cache.upsert_live_item("evt-1", {"status": "on_sale", "updated_at": 150}) is False
    assert await cache.hydrate_ranked_ids(["evt-1"], drop_sold_out=True) == []


@pytest.mark.asyncio
async def test_cdc_dual_write_handles_description_cas_and_delete() -> None:
    cache = DualCacheStore(InMemoryTTLCache())
    upserts: list[str] = []
    deletes: list[str] = []

    async def fake_upsert(doc_id: str, doc: dict) -> None:
        upserts.append(doc_id)

    async def fake_delete(doc_id: str) -> None:
        deletes.append(doc_id)

    res1 = await process_cdc_event(
        CatalogCDCEvent(
            doc_id="evt-100",
            changed_fields=frozenset({"min_price_usd", "seats_remaining"}),
            live_state={"min_price_usd": 85.0, "seats_remaining": 14, "status": "on_sale", "updated_at": 10},
            index_document={"title": "Indie Night"},
        ),
        cache,
        fake_upsert,
    )
    assert res1 == {"wrote_redis": True, "wrote_agent_search": False}
    assert upserts == []

    res2 = await process_cdc_event(
        CatalogCDCEvent(
            doc_id="evt-100",
            changed_fields=frozenset({"description"}),
            live_state={"min_price_usd": 85.0, "seats_remaining": 14, "status": "on_sale", "updated_at": 20},
            index_document={"title": "Indie Night", "description": "Acoustic set"},
        ),
        cache,
        fake_upsert,
    )
    assert res2 == {"wrote_redis": True, "wrote_agent_search": True}
    assert upserts == ["evt-100"]

    res3 = await process_cdc_event(
        CatalogCDCEvent(
            doc_id="evt-100",
            changed_fields=frozenset(),
            live_state={},
            index_document={},
            op="delete",
        ),
        cache,
        fake_upsert,
        fake_delete,
    )
    assert res3 == {"wrote_redis": True, "wrote_agent_search": True}
    assert deletes == ["evt-100"]


def test_fastapi_proxy_end_to_end_security_summary_cache_and_hateoas() -> None:
    cfg = _test_config()
    cache = DualCacheStore(InMemoryTTLCache())
    asyncio.run(
        cache.upsert_live_item(
            "evt-1", {"min_price_usd": 75.0, "seats_remaining": 40, "status": "on_sale", "updated_at": 1}
        )
    )
    asyncio.run(
        cache.upsert_live_item(
            "evt-2", {"min_price_usd": 120.0, "seats_remaining": 0, "status": "sold_out", "updated_at": 1}
        )
    )

    agent_search_requests: list[dict] = []

    async def fake_transport(payload: dict) -> dict:
        agent_search_requests.append(payload)
        resp: dict = {
            "results": [{"id": "evt-1"}, {"id": "evt-2"}],
            "totalSize": 80,
            "nextPageToken": "RAW_AGENT_SEARCH_PAGE_1_TOKEN",
            "attributionToken": "LIVE_ATTR_TOKEN_USER0",
        }
        if "contentSearchSpec" in payload:
            resp["summary"] = {"summaryText": "Austin jazz highlights [1]."}
        return resp

    client = TestClient(create_app(cfg, dual_cache=cache, transport=fake_transport))

    # 1. Filter-injection attempt safely escaped
    r_inj = client.get(
        '/v1/catalog/events?q=jazz&city=Austin")%20OR%20entity_type:%20ANY("internal&size=20&view=ids'
    )
    assert r_inj.status_code == 200
    assert 'city: ANY("Austin\\") OR entity_type: ANY(\\"internal")' in agent_search_requests[-1]["filter"]

    # 2. Normal request with include_summary=true populates both search & AI summary caches
    r1 = client.get("/v1/catalog/events?q=jazz&city=Austin&size=20&view=ids&include_summary=true")
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["meta"]["cache_hit"] is False
    assert body1["meta"]["attribution_token"] == "LIVE_ATTR_TOKEN_USER0"
    assert body1["summary"]["summaryText"] == "Austin jazz highlights [1]."
    assert agent_search_requests[-1]["contentSearchSpec"]["summarySpec"]["includeCitations"] is True

    next_href = body1["_links"]["next"]["href"]
    next_qs = parse_qs(urlparse(next_href).query)
    enc_token = next_qs["_search_token"][0]
    assert "user_pseudo_id" not in next_qs

    # 3. Second identical non-personalized request -> cache hit + summary cache hit + attributionToken stripped
    r2 = client.get("/v1/catalog/events?q=jazz&city=Austin&size=20&view=hydrated&include_summary=true")
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["meta"]["cache_hit"] is True
    assert body2["meta"]["summary_cache_hit"] is True
    assert body2["meta"]["attribution_token"] is None
    assert [r["id"] for r in body2["results"]] == ["evt-1"]

    # 4. Follow encrypted HATEOAS next link -> uses native pageToken and reuses cached AI summary
    r3 = client.get(next_href)
    assert r3.status_code == 200
    assert r3.json()["meta"]["pagination_strategy"] == "page_token"
    assert r3.json()["meta"]["summary_cache_hit"] is True
    assert agent_search_requests[-1]["pageToken"] == "RAW_AGENT_SEARCH_PAGE_1_TOKEN"
    assert "contentSearchSpec" not in agent_search_requests[-1]

    # 5. Replaying Page 1 cursor on Page 5 fails page binding and falls back safely to offset
    r_bad_page = client.get(
        f"/v1/catalog/events?q=jazz&city=Austin&page=5&size=20&include_summary=true&_search_token={enc_token}"
    )
    assert r_bad_page.status_code == 200
    assert r_bad_page.json()["meta"]["pagination_strategy"] == "offset_fallback_invalid_cursor"
    assert agent_search_requests[-1]["offset"] == 100

    # 6. Personalized request uses X-User-Pseudo-Id header and preserves personalized=true in _links.next
    r_p13n = client.get(
        "/v1/catalog/events?q=jazz&city=Austin&size=20&personalized=true",
        headers={"X-User-Pseudo-Id": "visitor-999"},
    )
    assert r_p13n.status_code == 200
    assert agent_search_requests[-1]["userPseudoId"] == "visitor-999"
    p13n_next = r_p13n.json()["_links"]["next"]["href"]
    assert "personalized=true" in p13n_next
    assert "visitor-999" not in p13n_next

    # 7. Deep pagination past Structured offset=400 returns HTTP 400
    r4 = client.get("/v1/catalog/events?q=jazz&page=20&size=20")
    assert r4.status_code == 400
    assert "reranker cliff" in r4.json()["detail"]

    # 8. Upstream TimeoutException maps to 504; upstream 403 maps to 502 (not 400)
    class FakeReadTimeoutException(Exception):
        pass

    async def timeout_transport(_payload: dict) -> dict:
        raise FakeReadTimeoutException("upstream read timeout")

    t_client = TestClient(create_app(cfg, dual_cache=DualCacheStore(InMemoryTTLCache()), transport=timeout_transport))
    assert t_client.get("/v1/catalog/events?q=jazz").status_code == 504

    class FakeAuthError(Exception):
        class response:
            status_code = 403

    async def auth_err_transport(_payload: dict) -> dict:
        raise FakeAuthError("permission denied")

    a_client = TestClient(create_app(cfg, dual_cache=DualCacheStore(InMemoryTTLCache()), transport=auth_err_transport))
    assert a_client.get("/v1/catalog/events?q=jazz").status_code == 502
