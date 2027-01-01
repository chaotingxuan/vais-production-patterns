#### GOOGLE CLOUD AGENT SEARCH: PRODUCTION BEST PRACTICES · PART 3 OF 5

# The Production Proxy Pattern for Agent Search: Pagination, Dual-Cache & FinOps

*Why high-traffic teams put a thin stateless facade in front of Agent Search on Gemini Enterprise Agent Platform, covering Ranked-IDs hydration, observed `nextPageToken` behavior, 3-tier pagination cliffs across Structured vs. Unstructured DataStores, async Redis dual-caching, and server-side FinOps switches.*

> **Series: Google Cloud Agent Search: Production Best Practices**
> - Part 1: Google Cloud Agent Search + AI Overviews: API Patterns Beyond the Quickstart
> - Part 2: Hybrid Ingestion in Agent Search: Batch vs. Streaming Without Race Conditions
> - **Part 3 (This Post): The Production Proxy Pattern for Agent Search: Pagination, Dual-Cache & FinOps**
> - Part 4: Test-Driven Agent Search: Benchmarks, LLM Judges & Safe Rank Tuning
> - Part 5: Architecting Multilingual Agent Search at 400M+ Scale
>
> *Disclaimer: Views and reference patterns here are my own and do not necessarily represent the views of Google. All examples use anonymized reference architectures and public Google Cloud Discovery Engine v1 APIs. Companion code is open-sourced in [`vais-production-patterns/03-production-proxy-dual-cache/`](https://github.com/chaotingxuan/vais-production-patterns/tree/main/03-production-proxy-dual-cache).*

---

## Why You Should Put a Thin Facade in Front of a Managed Search API

When a high-traffic consumer marketplace — say, a live-events platform serving ~10 million queries per day with 4× traffic surges during major on-sale drops — migrates from a legacy search stack onto **[Agent Search](https://docs.cloud.google.com/generative-ai-app-builder/docs)** on Gemini Enterprise Agent Platform (Google Cloud Agent Search), connecting web and mobile apps straight to the [Discovery Engine REST API](https://docs.cloud.google.com/generative-ai-app-builder/docs/reference/rest) creates three practical problems:

1. **Legacy API contracts do not match:** Existing clients expect stateless `page`/`size` pagination, HATEOAS `_links`, and domain-specific routes (`/suggest`, `/events`).
2. **Volatile data churns faster than a search index should:** Ticket prices and remaining seat counts change every second. Streaming every price tick into a search engine trips per-document rate limits (`1 QPS` per document ID) and hot-document deferral.
3. **Traffic spikes and add-on costs punish naive pass-throughs:** Sizing your QPM subscription to 4× peak bursts or running Semantic Search and AI Overviews on every single-word typeahead keystroke inflates your monthly Google Cloud bill substantially.

The fix is a thin, horizontally scalable **Production Search Proxy** (FastAPI on Cloud Run or Google Kubernetes Engine (GKE) with cached off-loop OAuth credentials, a single pooled `httpx.AsyncClient`, and `redis.asyncio`) backed by a **Dual-Cache Architecture** on Memorystore for Redis. Four design details separate a fragile wrapper from a production-ready search facade.

---

## 1. The Ranked-IDs Facade (`view=ids`) and Real Backend Payload Savings

Legacy marketplaces often expose separate endpoints for attractions, venues, and events. Behind a proxy, you can collapse them onto a **single Discovery Engine `v1` `:search` endpoint** and select entity types via a metadata `filter` (`entity_type: ANY("attraction", "venue")` for typeahead vs. `entity_type: ANY("event")` for search results). *(Security note: do not interpolate raw query parameters directly into filter strings. Strip control characters and escape `\` and `"` via a helper like `escape_filter_literal()` in `src/app.py` so an input like `city=Austin") OR entity_type: ANY("internal` cannot break out of your `entity_type` boundary.)*

Instead of duplicating rich catalog payloads (images, seating maps, dynamic prices) inside the search index, the proxy returns a minimal ranked list of IDs (`view=ids`) and hydrates display attributes separately:

```json
{
  "results": [
    { "id": "evt_10482", "type": "event", "rank": 1 },
    { "id": "evt_10489", "type": "event", "rank": 2 }
  ]
}
```

### Field-Mask Limitations and Two `retrievable: false` Coupling Rules

Public `v1` `SearchRequest` has **no `read_mask`, `field_mask`, or `view` field**. If you append the HTTP `$fields` query parameter to trim the JSON response, filtering happens only at the API gateway *after* Agent Search has already fetched and unpacked the full stored document. `$fields` reduces egress wire bytes and proxy JSON parsing, not backend compute or RPC latency.

To achieve backend payload and CPU savings at index time, mark bulky display fields as `"retrievable": false` in your DataStore JSON Schema. Agent Search omits them from the stored retrieval payload while still returning `SearchResult.id` and `Document.id`.

Before flipping fields to `"retrievable": false`, account for two architectural coupling rules:

> **Warning 1 (AI Overview Grounding Coupling):** On structured DataStores, managed AI Overviews (`summarySpec` and `:answer`) read their grounding text directly from `structData`, which contains **only `"retrievable": true` fields**. If this same DataStore serves managed AI Overviews (Sections 4 and 5), keep compact grounding text like `title` and `description` `"retrievable": true` while offloading bulky media, seating, and live-price payloads to Redis. Set all text fields `"retrievable": false` **only** on pure Ranked-IDs DataStores that do not invoke managed summaries.
>
> **Warning 2 (Part 3 and Part 4 Ranking Signal Coupling):** Any top-level numeric field referenced as a custom ranking signal (`c.popularity_score`) inside a `RANK_BY_FORMULA` expression (covered in Part 4) **must remain `"retrievable": true`**.

```json
{
  "properties": {
    "title":            { "type": "string", "keyPropertyMapping": "title", "retrievable": true },
    "description":      { "type": "string", "keyPropertyMapping": "description", "retrievable": true },
    "entity_type":      { "type": "string", "indexable": true, "searchable": false, "retrievable": true },
    "venue_name":       { "type": "string", "indexable": true, "searchable": true, "retrievable": false, "weight": "high" },
    "popularity_score": { "type": "number", "indexable": true, "retrievable": true }
  }
}
```

---

## 2. Stateless Pagination, `nextPageToken` Internals, and 3-Tier Ranking Cliffs

Bridging a stateless client API (`?page=2&size=20` with HATEOAS `_links.next.href`) to Google Cloud Agent Search requires understanding how `pageSize`, `offset`, and `pageToken` behave in serving.

First, `pageSize` is silently clamped (no error) to **100** for general structured/unstructured search (default 50), **50** for advanced website search, and **25** for basic website search. *(If you use the Node.js SDK, set `autoPaginate: false` explicitly so the client does not burn through pages automatically.)*

Second, three **observed serving behaviors** (subject to change across platform releases; do not treat internal token layouts or default tier boundaries as stable API contracts) rarely show up in quickstarts:

1. **`nextPageToken` behaves as an unsigned offset with a 72-hour TTL:** Under the hood, Agent Search encodes the next integer offset, a random UUID, and an expiration timestamp (`now + 72 hours`) into a reversed web-safe base64 string. It is **not encrypted** and **not HMAC-signed**.
2. **No parameter validation and no snapshot isolation:** Even though proto comments state that changing query parameters with a `pageToken` returns `INVALID_ARGUMENT`, serving currently does not hash or validate `query`, `filter`, `orderBy`, or `pageSize` against the token. It decodes the offset and re-executes the search fresh, so index drift and deep-offset limits apply equally to `pageToken` and `offset`.
3. **3-Tier Pagination Ranking Cliffs (Observed Defaults, Subject to Change):** Standard Agent Search does not return `INVALID_ARGUMENT` for large offsets; instead, ranking stages turn off sequentially as offset grows, and the Tier-1 boundary depends on your DataStore type:

| DataStore / Engine Type | Tier 1 (Full Stage 2 Neural Rerank & P13n) | Tier 2 (Stage 1 Only: Rerank/P13n OFF) | Tier 3 (Lightweight First-Stage Scoring) | Retrieval Cap (Past Cap Silently Clamped) |
| :--- | :--- | :--- | :--- | :--- |
| **Structured Search** *(single DataStore)* | `offset < 400` | `400` to `1,499` | `1,500` to `4,999` | `>= 5,000` *(repeats capped page)* |
| **Unstructured / Chunking / Healthcare** | `offset < 120` | `120` to `1,499` | `1,500` to `4,999` | `>= 5,000` *(repeats capped page)* |
| **Blended Multi-DataStore Engine** | `offset < 300` | `300` to `1,499` | `1,500` to `10,000` | `>= 10,001` *(repeats capped page)* |

Crossing from Tier 1 to Tier 2 causes an abrupt ranking discontinuity (duplicate or skipped items between consecutive pages), and paging past the retrieval cap repeats the same capped page while continuing to emit advancing `nextPageToken`s.

### Comparing Three Proxy Pagination Patterns

| Criteria | Option 1: Direct Offset Mapping | Option 2: AEAD Token-in-Link (Recommended) | Option 3: Server-Side Redis Token Cache |
| :--- | :--- | :--- | :--- |
| **Stateless proxy pods** | Yes | Yes | No (requires shared session token store) |
| **Parameter-tampering resilience** | N/A | **High** (AEAD + full SHA-256 query/page hash) | Medium (cache misses fall back) |
| **Client URL cleanliness** | Clean | Adds `_search_token` to `_links.next.href` | Clean |
| **Frontend coordination** | None | None (clients following `_links` adopt automatically) | None |

### Recommended Pattern: Fail-Closed AEAD HATEOAS Cursor + Reranker-Cliff Guard

Wrapping the `nextPageToken` returned by Agent Search in **AES-256-GCM** using a **required environment-supplied 32-byte key** (never a hardcoded default) and binding the full 32-byte SHA-256 digest of the canonical query parameters — **including `target_page` and `personalized`** — as AEAD `associated_data` provides tamper resistance and cross-page protection while keeping proxy pods stateless:

```text
aad           = SHA256(canonical_json({q, city, genre, size, intent, personalized, order_by, target_page}))
_search_token = Base64URL(nonce || AES_256_GCM_Encrypt(
    plaintext = JSON({"t": nextPageToken, "p": target_page, "i": issued_at}),
    aad       = aad
))
```

*(Operational note: rotate your cursor key periodically with a key-ID prefix well before approaching NIST's `2^32` random 96-bit nonce limit per AES-GCM key, and pass visitor identity like `X-User-Pseudo-Id` in HTTP headers or cookies rather than URL query parameters so `_links.next.href` does not leak visitor IDs into access logs or `Referer` headers.)*

In `src/pagination.py`:

```python
def resolve_pagination(
    *,
    page: int,
    size: int,
    encoded_cursor: str | None,
    bound_params: dict[str, Any],
    codec: StatelessCursorCodec,
    max_reranked_offset: int = 400,
) -> tuple[dict[str, Any], str]:
    offset = page * size
    if offset >= max_reranked_offset:
        raise ValueError(
            f"Requested offset {offset} meets or exceeds max_reranked_offset "
            f"({max_reranked_offset}); refine filters instead of deep paging past the reranker cliff."
        )

    if encoded_cursor and page > 0:
        decoded = codec.decode_and_verify(encoded_cursor, bound_params, expected_page=page)
        if decoded is not None and (decoded.target_page * size) < max_reranked_offset:
            return {"pageSize": size, "pageToken": decoded.agent_search_page_token}, "page_token"
        return {"pageSize": size, "offset": offset}, "offset_fallback_invalid_cursor"

    if offset > 0:
        return {"pageSize": size, "offset": offset}, "offset_direct"
    return {"pageSize": size}, "initial_page"
```

If someone edits a filter, replays Page 1's cursor onto Page 5, or flips `personalized`, `decode_and_verify` fails the AAD tag check and falls back cleanly to `offset`. Capping pagination before `max_reranked_offset` (`400` for Structured, `120` for Unstructured, `300` for Blended) prevents visitors from hitting the Tier 2 ranking discontinuity and prompts them to refine by city, date, or category instead.

---

## 3. Dual-Cache Real-Time Serving: Decoupling Volatile State from Semantic Search

In a live-events marketplace, event titles, descriptions, performers, and venues rarely change, while **minimum ticket price**, **seats remaining**, and **sold-out status** can change hundreds of times per minute during an on-sale surge.

![Figure 1: Production Search Proxy and Dual-Cache Architecture](../diagrams/part3_production_proxy_dual_cache.png)
*Figure 1: CDC dual-writes keep volatile price and inventory fresh in Redis Plane 1 (<50ms freshness, <5ms MGET hydration) while only semantic and filter edits write to Agent Search; the Read Path checks Plane 2 Surge Cache before calling Agent Search.*

The write-path filter in `src/cdc_consumer.py` handles three production scenarios:
1. **Pure volatile ticks write only to Redis Plane 1** (with an atomic monotonic `updated_at` Lua CAS check so out-of-order Apache Kafka or Cloud Pub/Sub retries do not overwrite `sold_out` with a stale `on_sale`).
2. **Indexed semantic and filter mutations (`title`, `description`, `venue_name`, `city`, `genre`, `event_start_epoch`, `popularity_score`) also call Agent Search `UpdateDocument`.**
3. **Cancel and delete events clear Redis Plane 1 and invoke `DeleteDocument`.**

```python
async def process_cdc_event(
    event: CatalogCDCEvent,
    dual_cache: DualCacheStore,
    agent_search_upsert: AgentSearchUpsertFn,
    agent_search_delete: AgentSearchDeleteFn | None = None,
) -> dict[str, bool]:
    if event.op == "delete":
        wrote_redis = await dual_cache.delete_live_item(event.doc_id)
        wrote_agent_search = False
        if agent_search_delete is not None:
            await agent_search_delete(event.doc_id)
            wrote_agent_search = True
        return {"wrote_redis": wrote_redis, "wrote_agent_search": wrote_agent_search}

    wrote_redis = await dual_cache.upsert_live_item(event.doc_id, event.live_state)
    wrote_agent_search = False
    if wrote_redis and (event.changed_fields & INDEXED_FIELDS):
        await agent_search_upsert(event.doc_id, event.index_document)
        wrote_agent_search = True
    return {"wrote_redis": wrote_redis, "wrote_agent_search": wrote_agent_search}
```

Two operational nuances on Plane 1 hydration (`src/cache.py`):
- **Do not expire unchanged items with a short TTL:** Because CDC fires only when a record mutates, setting a 1-hour TTL on Plane 1 causes unchanged live events to vanish into `{"status": "unknown"}`. Persist Plane 1 keys without a short TTL and configure a batched database read-through `catalog_loader` on misses, with fail-open handling if Redis blips.
- **Expect short-page shrinkage when filtering `sold_out` at read time:** Dropping sold-out items during `MGET` hydration means a requested `size=20` page may return 17–19 active items (`page.returnedCount`), which avoids showing unbuyable tickets. Over-fetch slightly if your UI requires exact fixed-length grids.

Separating volatile state from indexed fields delivers three practical benefits:
- **Sub-50ms freshness on prices and sold-out events** via a single async Redis `MGET` (<5ms at read time).
- **Avoidance of Agent Search hot-document throttling:** Pure price ticks do not hit the `1 QPS` per-document write guidance or trigger multi-minute single-document hotspot deferral (Part 2).
- **Peak surge absorption:** Sizing your Agent Search QPM subscription to average traffic and serving repeating head queries, typeahead, and AI summaries from Redis Plane 2 helps absorb 4× on-sale spikes without over-provisioning search capacity.

---

## 4. Caching Boundaries: Avoiding `attributionToken` Corruption

Before you put a Redis cache in front of `SearchResponse`, watch out for a silent failure mode that breaks Agent Search Personalization and Search Analytics.

Each `SearchResponse` returns an `attributionToken` encoding the search timestamp, a server-side join UUID, serving config, and experiment metadata. When you log clicks via `WriteUserEvent`, **the API validates only UTF-8 encoding and a 5,000-character limit**. If your proxy caches one `SearchResponse` and serves that exact `attributionToken` to 500 different visitors, each `WriteUserEvent` call still returns **`HTTP 200 OK`**.

Behind the scenes, three things break:
1. **Training label collapse:** Offline training pipelines group events by `attributionToken` and collapse them by `document_id`, silently **overwriting `N-1` visitors' clicks** and joining the sole surviving click to Visitor 0's serving features and experiment IDs.
2. **Dynamic Facets click model collapse:** Only one search and one click survive per token across all visitors.
3. **Personalization leakage:** Caching a personalized response serves Visitor 0's custom ranking to everyone else.

### Recommended Caching Matrix

| Artifact | Cache in Shared Redis? | Mandatory Rule |
| :--- | :---: | :--- |
| **Live catalog hydration (`MGET`)** | **Yes (Persistent + Read-Through)** | Updated by CDC with atomic monotonic `updated_at` CAS; appropriate across all traffic including personalized requests. |
| **AI Overview summaries** | **Yes (High ROI)** | Wired via `get_cached_summary` / `put_cached_summary` (`summary_ttl_seconds`); appropriate for identical non-personalized discovery queries and skips redundant `summarySpec` calls on page 2+. |
| **Typeahead and non-personalized head queries** | **Yes (With Stripping)** | **Strip `attributionToken`** on cache hits (`sanitized.pop("attributionToken", None)`); keep logging each visitor's genuine `userPseudoId`. |
| **Personalized search responses** | **No (Bypass Cache)** | Route live to Agent Search so each visitor receives individualized ranking and a unique `attributionToken`. |

Stripping `attributionToken` on non-personalized cache hits prevents training corruption while keeping online per-visitor history intact (since online personalization reads history by `userPseudoId`). The explicit trade-off: cached hits will not join into offline feature logs or Google Search Analytics, so keep live Agent Search serving enabled on traffic slices where you measure A/B conversion or collect personalization training events.

---

## 5. Server-Side FinOps Routing with `SearchRequest.searchAddonSpec`

Under Google Cloud Agent Search **[Configurable Pricing](https://cloud.google.com/generative-ai-app-builder/pricing)** (subscription Core Query Units plus consumption add-ons), public list rates for optional add-ons add up fast at 10M+ queries/day:
- **Semantic add-on:** `$0.75 / 1,000 queries`
- **KPI & Personalization add-on:** `$0.20 / 1,000 queries`
- **Core Generative Answers (AI Overview):** `$2.00 / 1,000 answers`

If an add-on is enabled at the Engine level, it is **on by default on every request**. A common mistake is trying to turn off personalization per request with `PersonalizationSpec`, which is `v1beta`-only and **does not stop KPI & Personalization add-on billing**.

In public Discovery Engine `v1`, dynamic per-request cost control lives in **`SearchRequest.searchAddonSpec`**. Classify query intent **server-side** (`classify_query_intent` in `src/finops.py`) rather than letting untrusted public clients toggle billing flags directly:

```json
{
  "query": "austin jazz festival",
  "pageSize": 10,
  "searchAddonSpec": {
    "disableSemanticAddOn": true,
    "disableKpiPersonalizationAddOn": true,
    "disableGenerativeAnswerAddOn": true
  }
}
```

Four verified billing and request rules belong directly in your proxy router (`src/finops.py`):
1. **Generative answers force Semantic billing:** If a request invokes generative answers (`summarySpec` or `session`), the Semantic add-on is still billed even if you set `disableSemanticAddOn: true`.
2. **`session` alone triggers Generative Answer billing:** Passing `SearchRequest.session` without `summarySpec` still flags the generative add-on as requested unless you explicitly set `disableGenerativeAnswerAddOn: true`.
3. **`session` and `summarySpec` are mutually exclusive:** Setting both `session` and `contentSearchSpec.summarySpec` on the same `SearchRequest` fails with `INVALID_ARGUMENT`. Use `summarySpec` for inline single-step summaries, or `session` (with `disableGenerativeAnswerAddOn: true`) for decoupled two-step `:search`-to-`:answer` flows (Part 1).
4. **`disableKpiPersonalizationAddOn: true` disables both KPI reranking and personalization:** Setting it saves the `$0.20 / 1,000` add-on charge on typeahead or explicit-`orderBy` queries, while intentionally disabling non-personalized click/conversion KPI reranking on those requests as well.

By classifying requests at the proxy — disabling Semantic, KPI/Personalization, and Generative Answers on typeahead and exact known-item lookups while enabling them selectively on open-ended discovery queries and reusing cached AI summaries on repeat or paginated views — you keep 85–90% of high-frequency traffic on base Query Units while reserving AI spend for queries where semantic discovery lifts conversion.

---

## 4 Takeaways for Production Search Architects

1. **Right-size `retrievable=false` for your actual feature set:** Do not expect `$fields` to cut Agent Search backend latency. Offload bulky display and price fields to persistent Redis Plane 1 `MGET` hydration, while keeping compact grounding fields (`title`, `description`) `retrievable=true` if serving managed AI Overviews and numeric `c.<field>` signals `retrievable=true` for custom formulas.
2. **Treat `nextPageToken` as an unverified offset and harden the proxy:** Escape all filter inputs against injection, require an env-supplied 32-byte AES-256-GCM key, bind `target_page` and `personalized` in full SHA-256 AAD, pass visitor IDs via headers, and cap pagination before your DataStore's observed reranker cliff (`400` Structured, `120` Unstructured, `300` Blended).
3. **Avoid sharing an `attributionToken` across visitors and keep the event loop non-blocking:** Cache OAuth credentials off-loop, share a pooled `httpx.AsyncClient` and fail-open `redis.asyncio`, persist Plane 1 with atomic monotonic `updated_at` CAS and read-through, cache AI summaries, bypass response cache for personalized traffic, and strip `attributionToken` on shared cache hits.
4. **Control add-on spend server-side with `SearchRequest.searchAddonSpec`:** Classify intent inside the proxy, and guard against the LLM-implies-Semantic, `session`-triggers-LLM, `session`+`summarySpec` exclusion, and KPI+Personalization coupling rules right inside your router.

---

## Next Steps

- **Run the companion code:** Explore the async FastAPI proxy routes, filter-injection guards, fail-closed AES-256-GCM cursor codec, async dual-cache + AI summary cache + `attributionToken` stripping utilities, CDC worker stubs, JSON schemas, hardened Dockerfile, and `pytest` suite in [`vais-production-patterns/03-production-proxy-dual-cache/`](https://github.com/chaotingxuan/vais-production-patterns/tree/main/03-production-proxy-dual-cache).
- **Validate production proxies and Redis CAS with our Agent Skill:** When building high-QPS proxy layers or caching tiers with your coding assistant, add the companion skill (`npx skills add chaotingxuan/vais-production-patterns -a antigravity`). It equips your AI agent with Part 3's exact timeout mappings, Redis atomic Lua patterns, and Dockerfile healthcheck blueprints out of the box.
- **Review the official docs:** Check the [Agent Search documentation](https://docs.cloud.google.com/generative-ai-app-builder/docs), the [Discovery Engine REST API reference](https://docs.cloud.google.com/generative-ai-app-builder/docs/reference/rest), and [Agent Search Configurable Pricing](https://cloud.google.com/generative-ai-app-builder/pricing).
- **Continue the series:** Read **Part 4: Test-Driven Agent Search: Benchmarks, LLM Judges & Safe Rank Tuning** to validate schema weights and custom ranking formulas before shipping them.
