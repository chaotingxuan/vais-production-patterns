"""FastAPI Production Search Proxy for Google Cloud Agent Search (Gemini Enterprise Agent Platform, Discovery Engine v1).

Exposes two drop-in marketplace routes backed by a single Agent Search Engine:
  - GET /v1/catalog/suggest  (typeahead: attractions + venues, non-semantic)
  - GET /v1/catalog/events   (full search: events, supports view=ids|hydrated,
                              include_summary, AEAD HATEOAS pagination, dual-cache, FinOps)
"""

from __future__ import annotations

import asyncio
import re
from contextlib import asynccontextmanager
from typing import Any, Awaitable, Callable
from urllib.parse import urlencode

from fastapi import FastAPI, Header, HTTPException, Query

from .cache import AsyncRedisCache, DualCacheStore, InMemoryTTLCache
from .config import ProxyConfig
from .finops import QueryIntentClass, apply_addon_spec, build_search_addon_spec, classify_query_intent
from .pagination import StatelessCursorCodec, resolve_pagination

AgentSearchTransport = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def escape_filter_literal(value: str) -> str:
    """Escape a user-provided filter string safely for Discovery Engine filter syntax.

    Rejects ASCII control characters and escapes backslashes and double quotes so
    untrusted inputs (e.g., `Austin") OR entity_type: ANY("internal`) cannot break
    out of `field: ANY("...")`.
    """
    cleaned = _CONTROL_CHAR_RE.sub("", value).strip()
    if not cleaned:
        raise ValueError("Filter value cannot be empty after removing control characters.")
    return cleaned.replace("\\", "\\\\").replace('"', '\\"')


def normalize_query_text(q: str) -> str:
    return " ".join(q.strip().split()).lower()


class PooledAgentSearchTransport:
    """Caches ADC credentials (refreshed off the event loop) and shares one pooled httpx client."""

    def __init__(self, config: ProxyConfig) -> None:
        self.config = config
        self._credentials: Any = None
        self._auth_lock = asyncio.Lock()
        self._http: Any = None

    async def start(self) -> None:
        import httpx

        if self._http is None:
            self._http = httpx.AsyncClient(
                timeout=self.config.timeout_seconds,
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
            )

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _get_token(self) -> str:
        import google.auth
        import google.auth.transport.requests

        if self._credentials is not None and self._credentials.valid and self._credentials.token:
            return str(self._credentials.token)

        async with self._auth_lock:
            if self._credentials is None:
                self._credentials, _ = await asyncio.to_thread(
                    google.auth.default,
                    scopes=["https://www.googleapis.com/auth/cloud-platform"],
                )
            if not self._credentials.valid or not self._credentials.token:
                await asyncio.to_thread(
                    self._credentials.refresh,
                    google.auth.transport.requests.Request(),
                )
            return str(self._credentials.token)

    async def __call__(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._http is None:
            await self.start()
        token = await self._get_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-Goog-User-Project": self.config.project_id,
        }
        resp = await self._http.post(self.config.search_url, json=payload, headers=headers)
        resp.raise_for_status()
        return resp.json()


def create_app(
    config: ProxyConfig | None = None,
    *,
    dual_cache: DualCacheStore | None = None,
    transport: AgentSearchTransport | None = None,
) -> FastAPI:
    cfg = config or ProxyConfig.from_env()
    if dual_cache is not None:
        cache = dual_cache
    elif cfg.redis_url:
        cache = DualCacheStore(
            AsyncRedisCache.from_url(cfg.redis_url),
            search_ttl_seconds=cfg.search_cache_ttl_seconds,
            summary_ttl_seconds=cfg.summary_cache_ttl_seconds,
            catalog_ttl_seconds=cfg.catalog_cache_ttl_seconds,
        )
    else:
        cache = DualCacheStore(
            InMemoryTTLCache(),
            search_ttl_seconds=cfg.search_cache_ttl_seconds,
            summary_ttl_seconds=cfg.summary_cache_ttl_seconds,
            catalog_ttl_seconds=cfg.catalog_cache_ttl_seconds,
        )

    codec = StatelessCursorCodec(cfg.cursor_key_bytes, ttl_seconds=cfg.cursor_ttl_seconds)
    pooled_transport = None if transport is not None else PooledAgentSearchTransport(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if pooled_transport is not None:
            await pooled_transport.start()
        try:
            yield
        finally:
            if pooled_transport is not None:
                await pooled_transport.close()
            if dual_cache is None:
                await cache.aclose()

    def _is_timeout_exc(exc: BaseException) -> bool:
        if isinstance(exc, TimeoutError):
            return True
        try:
            import httpx

            if isinstance(exc, httpx.TimeoutException):
                return True
        except ImportError:
            pass
        return "timeout" in type(exc).__name__.lower()

    async def call_agent_search(payload: dict[str, Any]) -> dict[str, Any]:
        fn = transport if transport is not None else pooled_transport
        assert fn is not None
        try:
            return await fn(payload)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 - map upstream HTTP/timeout errors cleanly
            if _is_timeout_exc(exc):
                raise HTTPException(status_code=504, detail="Upstream Agent Search timed out.") from exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 429:
                raise HTTPException(status_code=503, detail="Upstream Agent Search quota exhausted.") from exc
            if status in {400, 422}:
                raise HTTPException(status_code=400, detail=f"Upstream Agent Search rejected request ({status}).") from exc
            # Map upstream 401/403/404 (auth/config errors) and 5xx cleanly to 502 Bad Gateway.
            raise HTTPException(status_code=502, detail="Upstream Agent Search unavailable.") from exc

    app = FastAPI(
        title="Google Cloud Agent Search Production Proxy",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/catalog/suggest")
    async def suggest(
        q: str = Query(..., min_length=1),
        size: int = Query(default=10, ge=1, le=25),
    ) -> dict[str, Any]:
        """Typeahead suggestions: always cached, semantic & p13n disabled for 1x core cost."""
        q_norm = normalize_query_text(q)
        cache_params = {"q": q_norm, "size": size}
        cached = await cache.get_cached_search("suggest", cache_params, personalized=False)
        cache_hit = cached is not None

        if cached is None:
            decision = build_search_addon_spec(QueryIntentClass.TYPEAHEAD, personalized=False)
            payload = apply_addon_spec(
                {
                    "query": q.strip(),
                    "pageSize": size,
                    "filter": 'entity_type: ANY("attraction", "venue")',
                },
                decision,
            )
            raw = await call_agent_search(payload)
            await cache.put_cached_search("suggest", cache_params, raw, personalized=False)
            response_body = raw
        else:
            response_body = cached

        ranked = []
        for rank_idx, item in enumerate(response_body.get("results", []), start=1):
            doc = item.get("document", {})
            struct = doc.get("structData", {})
            ranked.append(
                {
                    "id": item.get("id") or doc.get("id"),
                    "type": struct.get("entity_type", "attraction"),
                    "rank": rank_idx,
                }
            )
        return {"results": ranked, "meta": {"cache_hit": cache_hit}}

    @app.get("/v1/catalog/events")
    async def search_events(
        q: str = Query(..., min_length=1),
        city: str | None = Query(default=None),
        genre: str | None = Query(default=None),
        page: int = Query(default=0, ge=0),
        size: int = Query(default=20, ge=1, le=100),
        view: str = Query(default="ids", pattern="^(ids|hydrated)$"),
        include_summary: bool = Query(default=False),
        personalized: bool = Query(default=False),
        order_by: str | None = Query(default=None),
        _search_token: str | None = Query(default=None),
        x_user_pseudo_id: str | None = Header(default=None, alias="X-User-Pseudo-Id"),
    ) -> dict[str, Any]:
        """Full event search with AEAD HATEOAS cursors, dual-cache hydration, summary cache, and FinOps."""
        q_norm = normalize_query_text(q)
        intent = classify_query_intent(q, include_summary=include_summary)

        try:
            escaped_city = escape_filter_literal(city) if city else None
            escaped_genre = escape_filter_literal(genre) if genre else None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        bound_params = {
            "q": q_norm,
            "city": escaped_city,
            "genre": escaped_genre,
            "size": size,
            "intent": intent.value,
            "personalized": personalized,
            "include_summary": include_summary,
            "order_by": order_by,
        }
        try:
            page_fields, page_strategy = resolve_pagination(
                page=page,
                size=size,
                encoded_cursor=_search_token,
                bound_params=bound_params,
                codec=codec,
                max_reranked_offset=cfg.max_reranked_offset,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        cache_params = {**bound_params, "page": page}
        cached = await cache.get_cached_search("events", cache_params, personalized=personalized)
        cache_hit = cached is not None

        # Include order_by in summary cache key because top-K docs change under explicit sorting.
        summary_params = {"q": q_norm, "city": escaped_city, "genre": escaped_genre, "order_by": order_by}
        cached_summary = (
            await cache.get_cached_summary(summary_params, personalized=personalized)
            if include_summary
            else None
        )
        summary_cache_hit = cached_summary is not None

        if cached is None:
            filters = ['entity_type: ANY("event")']
            if escaped_city:
                filters.append(f'city: ANY("{escaped_city}")')
            if escaped_genre:
                filters.append(f'genre: ANY("{escaped_genre}")')

            need_live_summary = include_summary and cached_summary is None
            decision = build_search_addon_spec(
                intent,
                personalized=personalized,
                request_summary=need_live_summary,
                has_explicit_order_by=bool(order_by),
            )
            payload: dict[str, Any] = {
                "query": q.strip(),
                "filter": " AND ".join(filters),
                **page_fields,
            }
            if need_live_summary:
                # Citation indices match unfiltered Page-0 order; disable when page>0 or hydrated drops sold-out items.
                safe_citations = page == 0 and view != "hydrated"
                payload["contentSearchSpec"] = {
                    "summarySpec": {
                        "summaryResultCount": 5,
                        "includeCitations": safe_citations,
                        "ignoreAdversarialQuery": True,
                        "ignoreNonSummarySeekingQuery": True,
                    }
                }
            if order_by:
                payload["orderBy"] = order_by
            if x_user_pseudo_id:
                payload["userPseudoId"] = x_user_pseudo_id
            payload = apply_addon_spec(payload, decision)

            raw = await call_agent_search(payload)
            await cache.put_cached_search("events", cache_params, raw, personalized=personalized)
            if need_live_summary and raw.get("summary"):
                await cache.put_cached_summary(summary_params, raw["summary"], personalized=personalized)
                cached_summary = raw["summary"]
            response_body = raw
        else:
            response_body = cached

        ranked_ids = [
            str(item.get("id") or item.get("document", {}).get("id"))
            for item in response_body.get("results", [])
        ]

        if view == "hydrated":
            results = await cache.hydrate_ranked_ids(ranked_ids, drop_sold_out=True)
        else:
            results = [
                {"id": doc_id, "type": "event", "rank": idx}
                for idx, doc_id in enumerate(ranked_ids, start=1)
            ]

        links: dict[str, dict[str, str]] = {}
        next_search_token = response_body.get("nextPageToken")
        next_page = page + 1
        next_offset = next_page * size
        if next_search_token and next_offset < cfg.max_reranked_offset:
            encrypted = codec.encode(next_search_token, bound_params, target_page=next_page)
            next_qs: dict[str, Any] = {
                "q": q.strip(),
                "page": next_page,
                "size": size,
                "view": view,
                "_search_token": encrypted,
            }
            if personalized:
                next_qs["personalized"] = "true"
            if include_summary:
                next_qs["include_summary"] = "true"
            if city:
                next_qs["city"] = city
            if genre:
                next_qs["genre"] = genre
            if order_by:
                next_qs["order_by"] = order_by
            # Note: X-User-Pseudo-Id stays in request headers/cookies, never leaked in URL query params.
            links["next"] = {"href": f"/v1/catalog/events?{urlencode(next_qs)}"}

        out: dict[str, Any] = {
            "results": results,
            "page": {
                "size": size,
                "number": page,
                "returnedCount": len(results),
                "totalElementsEstimate": response_body.get("totalSize", len(ranked_ids)),
                "maxRerankedOffset": cfg.max_reranked_offset,
            },
            "_links": links,
            "meta": {
                "cache_hit": cache_hit,
                "summary_cache_hit": summary_cache_hit,
                "intent_class": intent.value,
                "pagination_strategy": page_strategy,
                # Attribution token is present ONLY on live uncached responses.
                "attribution_token": response_body.get("attributionToken"),
            },
        }
        if include_summary:
            out["summary"] = cached_summary or response_body.get("summary")
        return out

    return app


def get_app() -> FastAPI:
    """ASGI factory entrypoint (`uvicorn src.app:get_app --factory`) avoiding import-time env failures."""
    return create_app()
