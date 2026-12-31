"""Async Dual-Mode Multilingual Search Gateway for Google Cloud Agent Search (Gemini Enterprise Agent Platform, Discovery Engine v1).

Mode 1 (In-Language Precision):
    Scopes `dataStoreSpecs` to a single language-partitioned DataStore so the
    serving engine skips all other DataStores at ingress, runs the single-store
    fast path (preserving `orderBy` and `queryExpansionSpec`), and aligns
    query-time morphology and catalog language to the partition's language.

Mode 2 (Cross-Lingual Discovery):
    Issues two async `SearchRequest` calls in parallel with partial-failure isolation:
      - Query A: user's native-language DataStore
      - Query B: all non-native language DataStores
    Because native documents are absent from Query B, cross-lingual dense
    matches are never starved out of Stage 1 before neural reranking.

    Note on Mode 2 Pagination:
      - Forwarding `offset` or `pageToken` identically to Query A and Query B corrupts
        global RRF ordering. Prefer UI Separation (each tab keeps its own independent
        `pageToken`) or over-fetch `top(offset + page_size)` up to a page cap before RRF.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, Field

from .config import GatewayConfig
from .rrf import FusedDocument, RankedDocument, reciprocal_rank_fusion

_DS_FROM_NAME_RE = re.compile(r"/dataStores/([^/]+)/")


class GatewayQuery(BaseModel):
    """Input contract for the multilingual search gateway."""

    query: str = Field(..., min_length=1)
    user_language: str = Field(default="en", description="BCP-47 locale, e.g. 'en', 'es-MX', 'es_MX', 'de'.")
    cross_lingual: bool = Field(
        default=False,
        description="False = Mode 1 (single-partition fast path); True = Mode 2 (parallel dual fanout).",
    )
    merge_mode: str = Field(
        default="separated",
        pattern="^(separated|rrf)$",
        description="'separated' returns dedicated native and international streams; 'rrf' returns one blended list.",
    )
    page_size: int = Field(default=10, ge=1, le=100)
    filter_expr: str | None = Field(
        default=None,
        description="Optional Agent Search metadata filter (fields must exist across all targeted DataStore schemas).",
    )
    order_by: str | None = Field(
        default=None,
        description="Optional sort order (active on single-DataStore calls; incompatible with Mode 2 merge_mode='rrf').",
    )
    rrf_k: int = Field(default=60, ge=1)
    native_weight: float = Field(default=1.0, gt=0.0)
    international_weight: float = Field(default=0.85, gt=0.0)


class GatewayResponse(BaseModel):
    """Structured response supporting both UI separation and RRF blending."""

    mode: str
    merge_mode: str
    primary_datastore: str
    queried_datastores: list[str]
    native_results: list[dict[str, Any]]
    international_results: list[dict[str, Any]] = Field(default_factory=list)
    blended_results: list[dict[str, Any]] = Field(default_factory=list)
    total_api_calls: int
    degraded: bool = False
    warnings: list[str] = Field(default_factory=list)


SearchTransport = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


def build_search_payload(
    config: GatewayConfig,
    req: GatewayQuery,
    datastore_ids: list[str],
    *,
    include_single_store_features: bool,
) -> dict[str, Any]:
    """Construct a public Discovery Engine v1 SearchRequest payload."""
    if not datastore_ids:
        raise ValueError("At least one DataStore ID is required.")
    if len(datastore_ids) > 50:
        raise ValueError("Discovery Engine v1 supports at most 50 DataStores per SearchRequest.")

    payload: dict[str, Any] = {
        "query": req.query,
        "pageSize": req.page_size,
        # Sets query-understanding language preference (normalized to BCP-47 hyphen format).
        "languageCode": req.user_language.replace("_", "-"),
        "dataStoreSpecs": [
            {"dataStore": config.datastore_resource(ds_id)}
            for ds_id in datastore_ids
        ],
    }
    if req.filter_expr:
        payload["filter"] = req.filter_expr

    # Single-DataStore requests preserve orderBy and automatic query expansion.
    if include_single_store_features:
        if req.order_by:
            payload["orderBy"] = req.order_by
        payload["queryExpansionSpec"] = {"condition": "AUTO"}

    return payload


def _extract_datastore_id(doc_name: str, fallback: str = "") -> str:
    m = _DS_FROM_NAME_RE.search(doc_name)
    return m.group(1) if m else fallback


def _parse_results(
    raw_response: dict[str, Any],
    stream_name: str,
    *,
    default_datastore_id: str = "",
) -> list[RankedDocument]:
    parsed: list[RankedDocument] = []
    for idx, item in enumerate(raw_response.get("results", []), start=1):
        doc = item.get("document", {})
        struct = doc.get("structData", {})
        doc_id = str(item.get("id") or doc.get("id") or f"{stream_name}-{idx}")
        doc_name = str(doc.get("name", ""))
        ds_id = _extract_datastore_id(doc_name, fallback=default_datastore_id)
        doc_key = doc_name if doc_name else (f"{ds_id}:{doc_id}" if ds_id else f"{stream_name}:{doc_id}")
        parsed.append(
            RankedDocument(
                doc_id=doc_id,
                doc_key=doc_key,
                datastore_id=ds_id,
                title=str(struct.get("title", "")),
                language_code=str(struct.get("language_code", "unknown")),
                stream=stream_name,
                native_rank=idx,
                metadata={
                    k: v
                    for k, v in struct.items()
                    if k not in {"title", "language_code"}
                },
            )
        )
    return parsed


def _doc_to_dict(doc: RankedDocument) -> dict[str, Any]:
    return {
        "id": doc.doc_id,
        "doc_key": doc.canonical_key,
        "datastore_id": doc.datastore_id,
        "title": doc.title,
        "language_code": doc.language_code,
        "native_rank": doc.native_rank,
        "metadata": doc.metadata,
    }


def _fused_to_dict(doc: FusedDocument) -> dict[str, Any]:
    return {
        "id": doc.doc_id,
        "doc_key": doc.doc_key,
        "datastore_id": doc.datastore_id,
        "title": doc.title,
        "language_code": doc.language_code,
        "rrf_score": doc.rrf_score,
        "source_streams": list(doc.source_streams),
        "native_ranks": doc.native_ranks,
        "metadata": doc.metadata,
    }


class MultilingualSearchGateway:
    """Dual-mode gateway over a language-partitioned Multi-DataStore Agent Search Engine.

    Caches ADC credentials (refreshed off the event loop via `asyncio.to_thread`) and
    reuses a single pooled `httpx.AsyncClient` so Mode 2 `asyncio.gather()` fanout
    executes genuinely in parallel.
    """

    def __init__(
        self,
        config: GatewayConfig,
        transport: SearchTransport | None = None,
    ) -> None:
        self.config = config
        self._custom_transport = transport
        self._credentials: Any = None
        self._auth_lock = asyncio.Lock()
        self._http: Any = None

    async def __aenter__(self) -> "MultilingualSearchGateway":
        if self._custom_transport is None:
            await self._ensure_http()
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.aclose()

    async def _ensure_http(self) -> Any:
        if self._http is None:
            import httpx

            self._http = httpx.AsyncClient(
                timeout=self.config.timeout_seconds,
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
            )
        return self._http

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _get_bearer_token(self) -> str:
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

    async def _default_http_transport(self, payload: dict[str, Any]) -> dict[str, Any]:
        client = await self._ensure_http()
        token = await self._get_bearer_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-Goog-User-Project": self.config.project_id,
        }
        resp = await client.post(self.config.search_url, json=payload, headers=headers)
        resp.raise_for_status()
        return resp.json()

    async def _send(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._custom_transport is not None:
            return await self._custom_transport(payload)
        return await self._default_http_transport(payload)

    async def search(self, req: GatewayQuery) -> GatewayResponse:
        primary_ds = self.config.primary_datastore_id(req.user_language)
        other_ds_ids = self.config.cross_lingual_datastore_ids(req.user_language)

        # Mode 1: In-Language Precision (or single configured partition)
        if not req.cross_lingual or not other_ds_ids:
            payload = build_search_payload(
                self.config,
                req,
                [primary_ds],
                include_single_store_features=True,
            )
            raw_native = await self._send(payload)
            native_docs = _parse_results(raw_native, "native", default_datastore_id=primary_ds)
            warnings: list[str] = []
            if req.cross_lingual and not other_ds_ids:
                warnings.append("Only one DataStore partition is configured; fell back to Mode 1.")
            return GatewayResponse(
                mode="in_language_precision",
                merge_mode="separated",
                primary_datastore=primary_ds,
                queried_datastores=[primary_ds],
                native_results=[_doc_to_dict(d) for d in native_docs],
                total_api_calls=1,
                warnings=warnings,
            )

        # M3: Reject combining order_by with Mode 2 RRF (Query A is sorted, Query B is relevance-ranked).
        if req.order_by and req.merge_mode == "rrf":
            raise ValueError(
                "Cannot combine `order_by` with `merge_mode='rrf'` in Mode 2: multi-DataStore "
                "Query B does not support `orderBy`, so RRF would fuse a sorted list with a "
                "relevance-ranked list. Use `merge_mode='separated'` or omit `order_by`."
            )

        # Mode 2: Cross-Lingual Discovery (parallel dual fanout with partial-failure isolation)
        native_payload = build_search_payload(
            self.config,
            req,
            [primary_ds],
            include_single_store_features=True,
        )
        intl_payload = build_search_payload(
            self.config,
            req,
            other_ds_ids,
            include_single_store_features=False,
        )

        raw_native, raw_intl = await asyncio.gather(
            self._send(native_payload),
            self._send(intl_payload),
            return_exceptions=True,
        )

        degraded = False
        warnings = []
        if isinstance(raw_native, BaseException) and isinstance(raw_intl, BaseException):
            raise raw_native

        if isinstance(raw_native, BaseException):
            degraded = True
            warnings.append(f"Native Query A failed ({raw_native}); returning international leg only.")
            native_docs: list[RankedDocument] = []
        else:
            native_docs = _parse_results(raw_native, "native", default_datastore_id=primary_ds)

        if isinstance(raw_intl, BaseException):
            degraded = True
            warnings.append(f"Cross-lingual Query B failed ({raw_intl}); degraded gracefully to Query A.")
            intl_docs: list[RankedDocument] = []
        else:
            intl_docs = _parse_results(raw_intl, "international")

        blended: list[dict[str, Any]] = []
        if req.merge_mode == "rrf":
            fused = reciprocal_rank_fusion(
                {"native": native_docs, "international": intl_docs},
                k=req.rrf_k,
                stream_weights={
                    "native": req.native_weight,
                    "international": req.international_weight,
                },
                top_n=req.page_size,
            )
            blended = [_fused_to_dict(d) for d in fused]

        return GatewayResponse(
            mode="cross_lingual_dual_fanout",
            merge_mode=req.merge_mode,
            primary_datastore=primary_ds,
            queried_datastores=[primary_ds, *other_ds_ids],
            native_results=[_doc_to_dict(d) for d in native_docs],
            international_results=[_doc_to_dict(d) for d in intl_docs],
            blended_results=blended,
            total_api_calls=2,
            degraded=degraded,
            warnings=warnings,
        )
