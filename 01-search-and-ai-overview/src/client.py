"""Decoupled Two-Step Search + AI Overview client (including `:streamAnswer` chunk parser)
and Built-in Agent Search Answers vs. ADK + Gemini architecture router.

Production fixes applied:
  - Decouples `search_step1()` and `answer_step2()` / `stream_answer_step2()` so UIs
    render search links in ~200ms while loading/streaming the AI Overview asynchronously.
  - Caches ADC OAuth credentials and refreshes via `asyncio.to_thread` only when expired,
    reusing a single pooled `httpx.AsyncClient` across requests.
  - Implements incremental JSON-array stream parsing (`[{...}, {...}]`) for REST `:streamAnswer`.
  - Uses valid `unstructuredDocumentInfo` with inline `extractiveSegments` when falling back
    to `searchSpec.searchResultList` (never bare `{"document": "..."}`).
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable

from .config import AgentSearchOverviewConfig
from .fallbacks import parse_answer_citations, parse_extractive_segments
from .specs import (
    GroundingFilteringLevel,
    SearchRequestOptions,
    build_answer_payload,
    build_search_payload,
    build_unstructured_search_result_entry,
)

HttpPostFn = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]
HttpStreamFn = Callable[[str, dict[str, Any]], AsyncIterator[str]]


@dataclass(frozen=True)
class OverviewArchitectureChoice:
    """Routing verdict between built-in Agent Search Answers and custom ADK + Gemini."""

    backend: str  # 'agent_search_answer_api' or 'adk_plus_gemini'
    rationale: str


def choose_overview_architecture(
    *,
    needs_multi_tool_actions: bool = False,
    needs_custom_json_schema: bool = False,
    needs_strict_grounding_score: bool = True,
    single_corpus_qa: bool = True,
) -> OverviewArchitectureChoice:
    """Select between managed Agent Search `:answer` and custom ADK + Gemini Flash-Lite."""
    if needs_multi_tool_actions or needs_custom_json_schema:
        return OverviewArchitectureChoice(
            backend="adk_plus_gemini",
            rationale=(
                "Wrap Agent Search `:search` (extractive segments) as a retrieval tool inside "
                "ADK + Gemini Flash-Lite when you need multi-tool calls, custom JSON schemas, "
                "or cross-system workflow orchestration."
            ),
        )
    if single_corpus_qa and needs_strict_grounding_score:
        return OverviewArchitectureChoice(
            backend="agent_search_answer_api",
            rationale=(
                "Use built-in Agent Search `:answer` / `:streamAnswer` for single-corpus "
                "AI Overviews with turnkey inline citations, groundingScore filtering, and "
                "zero extra orchestration services."
            ),
        )
    return OverviewArchitectureChoice(
        backend="agent_search_answer_api",
        rationale="Default to built-in Agent Search `:answer` for lowest maintenance overhead.",
    )


async def iter_rest_json_array_stream(chunks: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    """Incrementally decode a Discovery Engine REST `:streamAnswer` JSON array `[{...}, {...}]`.

    Raises ValueError if the stream ends prematurely (truncated JSON or missing closing `]`).
    """
    decoder = json.JSONDecoder()
    buf = ""
    started = False
    closed = False

    async for chunk in chunks:
        buf += chunk
        while True:
            buf = buf.lstrip()
            if not buf:
                break
            if closed:
                raise ValueError("Unexpected trailing data after closing ']' in :streamAnswer response.")
            if not started:
                if buf[0] == "[":
                    started = True
                    buf = buf[1:]
                    continue
                raise ValueError("Expected JSON array '[' at start of :streamAnswer response.")
            if buf[0] == ",":
                buf = buf[1:]
                continue
            if buf[0] == "]":
                closed = True
                buf = buf[1:]
                continue
            try:
                obj, end_idx = decoder.raw_decode(buf)
            except json.JSONDecodeError:
                # Incomplete JSON object across chunk boundary; wait for more bytes.
                break
            if isinstance(obj, dict):
                yield obj
            buf = buf[end_idx:]

    if not started or not closed or buf.strip():
        raise ValueError("Truncated or malformed :streamAnswer JSON array stream (missing closing ']').")


class SearchAndOverviewClient:
    """Async decoupled `:search` -> `:answer` / `:streamAnswer` client with pooled HTTP & cached ADC."""

    def __init__(
        self,
        config: AgentSearchOverviewConfig,
        *,
        post_fn: HttpPostFn | None = None,
        stream_fn: HttpStreamFn | None = None,
        http_client: Any | None = None,
    ) -> None:
        self.config = config
        self._post = post_fn or self._default_post
        self._stream = stream_fn or self._default_stream
        self._http_client = http_client
        self._owns_client = http_client is None
        self._credentials: Any | None = None
        self._auth_lock = asyncio.Lock()

    async def __aenter__(self) -> "SearchAndOverviewClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    async def _get_http_client(self) -> Any:
        if self._http_client is None:
            import httpx

            self._http_client = httpx.AsyncClient(timeout=self.config.timeout_seconds)
        return self._http_client

    async def _get_auth_headers(self) -> dict[str, str]:
        async with self._auth_lock:
            if self._credentials is None or not getattr(self._credentials, "valid", False):
                def _load_or_refresh() -> Any:
                    import google.auth
                    import google.auth.transport.requests

                    creds = self._credentials
                    if creds is None:
                        creds, _ = google.auth.default(
                            scopes=["https://www.googleapis.com/auth/cloud-platform"]
                        )
                    if not creds.valid:
                        creds.refresh(google.auth.transport.requests.Request())
                    return creds

                self._credentials = await asyncio.to_thread(_load_or_refresh)
            token = self._credentials.token
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-Goog-User-Project": self.config.project_id,
        }

    async def _default_post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = await self._get_auth_headers()
        client = await self._get_http_client()
        resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        return resp.json()

    async def _default_stream(self, url: str, payload: dict[str, Any]) -> AsyncIterator[str]:
        headers = await self._get_auth_headers()
        client = await self._get_http_client()
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            if resp.status_code >= 400:
                await resp.aread()
                resp.raise_for_status()
            async for text_chunk in resp.aiter_text():
                yield text_chunk

    async def search_step1(
        self,
        query: str,
        *,
        retrieval_locale: str = "en-US",
        page_size: int = 10,
        is_multi_datastore_engine: bool = False,
    ) -> dict[str, Any]:
        """Step 1 (~200ms): Fast `:search` returning ranked results + persisted session/queryId."""
        search_payload = build_search_payload(
            SearchRequestOptions(
                query=query,
                page_size=page_size,
                retrieval_locale=retrieval_locale,
                is_multi_datastore_engine=is_multi_datastore_engine,
                include_inline_summary=False,
                session_resource=self.config.auto_session_resource,
                # On single-DS Configurable Pricing engines, suppress Step 1 LLM billing.
                suppress_search_llm_billing_on_session=True,
            )
        )
        raw_search = await self._post(self.config.search_url, search_payload)
        parsed_results = parse_extractive_segments(raw_search)
        session_info = raw_search.get("sessionInfo", {})
        return {
            "query": query,
            "session": session_info.get("name"),
            "query_id": session_info.get("queryId"),
            "search_results": parsed_results,
        }

    def _build_step2_payload(
        self,
        step1_result: dict[str, Any],
        *,
        answer_language_code: str,
        grounding_level: GroundingFilteringLevel,
        streaming: bool,
    ) -> dict[str, Any]:
        session_name = step1_result.get("session")
        query_id = step1_result.get("query_id")
        fallback_entries = None
        if not (session_name and query_id):
            # Clear partial session/queryId cleanly when falling back to inline searchResultList.
            session_name = None
            query_id = None
            fallback_entries = []
            for item in step1_result.get("search_results", [])[:5]:
                segs = [s["content"] for s in item.get("segments", []) if s.get("content")]
                if item.get("document_name") and segs:
                    fallback_entries.append(
                        build_unstructured_search_result_entry(
                            document_name=item["document_name"],
                            uri=item.get("link", ""),
                            title=item.get("title", ""),
                            extractive_segments=segs,
                        )
                    )
        return build_answer_payload(
            query=step1_result["query"],
            answer_language_code=answer_language_code,
            session=session_name,
            query_id=query_id,
            search_result_entries=fallback_entries or None,
            grounding_level=grounding_level,
            streaming=streaming,
        )

    async def answer_step2(
        self,
        step1_result: dict[str, Any],
        *,
        answer_language_code: str = "en",
        grounding_level: GroundingFilteringLevel = GroundingFilteringLevel.HIGH,
    ) -> dict[str, Any]:
        """Step 2 (async unary): Reuse Step 1 results via `:answer` with 0 extra Search billing."""
        payload = self._build_step2_payload(
            step1_result,
            answer_language_code=answer_language_code,
            grounding_level=grounding_level,
            streaming=False,
        )
        raw_answer = await self._post(self.config.answer_url, payload)
        return parse_answer_citations(raw_answer)

    async def stream_answer_step2(
        self,
        step1_result: dict[str, Any],
        *,
        answer_language_code: str = "en",
        grounding_level: GroundingFilteringLevel = GroundingFilteringLevel.HIGH,
    ) -> AsyncIterator[dict[str, Any]]:
        """Step 2 (server-streaming): Yield parsed partial/final frames from `:streamAnswer`."""
        payload = self._build_step2_payload(
            step1_result,
            answer_language_code=answer_language_code,
            grounding_level=grounding_level,
            streaming=True,
        )
        raw_chunks = self._stream(self.config.stream_answer_url, payload)
        async for frame in iter_rest_json_array_stream(raw_chunks):
            if "error" in frame and frame["error"]:
                raise RuntimeError(f"Discovery Engine :streamAnswer mid-stream error: {frame['error']}")
            yield parse_answer_citations(frame)
