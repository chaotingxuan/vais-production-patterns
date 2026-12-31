# Reference 03: Production Proxy Pattern, Pagination, Dual-Cache & FinOps

Load this reference when building a stateless FastAPI/Cloud Run/GKE facade in front of Agent Search, designing `retrievable: false` Ranked-IDs schemas, bridging stateless pagination, configuring Redis dual-caching, protecting `attributionToken`, or implementing server-side `searchAddonSpec` FinOps.

## 1. Ranked-IDs Facade & `retrievable: false` Coupling Rules
- Collapse legacy entity routes (`/suggest`, `/events`) onto one `:search` call using metadata `filter`. Always sanitize user inputs (`escape_filter_literal`: strip control chars, escape `\` and `"`) before interpolating into filter strings.
- Public `v1` `SearchRequest` has **no `field_mask`/`read_mask`**. HTTP `$fields` trims API gateway egress only (zero backend compute/latency savings).
- Genuine backend savings require setting bulky display fields `"retrievable": false` in the DataStore JSON Schema — with **two mandatory coupling checks**:
  1. **AI Overview Grounding Coupling:** On structured DataStores, managed AI Overviews (`summarySpec` / `:answer`) read grounding text from `structData` (`retrievable: true` fields ONLY). Keep compact grounding fields (`title`, `description`) `retrievable: true` if serving managed AI Overviews.
  2. **Part 4 Ranking Signal Coupling:** Any top-level numeric field used as `c.<field>` in `RANK_BY_FORMULA` MUST remain `"retrievable": true`.

## 2. Pagination, Observed `nextPageToken` Internals & 3-Tier Cliffs
- `pageSize` silently clamps to **100** (general structured/unstructured, default 50), **50** (advanced website), **25** (basic website).
- **Observed serving behaviors (subject to change across platform releases; not stable API contracts):**
  - `nextPageToken` is an unsigned, unencrypted reversed web-safe base64 offset + UUID + 72-hour TTL with no parameter hash validation and no snapshot isolation.
  - **Observed 3-Tier Pagination Ranking Cliffs:**

| DataStore / Engine Type | Tier 1 (Full Stage 2 Neural Rerank & P13n) | Tier 2 (Stage 1 Only — Rerank OFF) | Tier 3 (Lightweight Scoring) | Retrieval Cap (Repeats Page) |
| :--- | :--- | :--- | :--- | :--- |
| **Structured** (single store) | `offset < 400` | `400`–`1,499` | `1,500`–`4,999` | `>= 5,000` |
| **Chunking / Healthcare** | `offset < 120` | `120`–`1,499` | `1,500`–`4,999` | `>= 5,000` |
| **Unstructured (Snippets)** | `offset < 120` | `120`–`1,499` | `1,500`–`10,000` | `>= 10,001` |
| **Blended Multi-DataStore** | `offset < 300` | `300`–`1,499` | `1,500`–`10,000` | `>= 10,001` |

- **Recommended Proxy Cursor Pattern:** Wrap `nextPageToken` in **AES-256-GCM** using a **fail-closed env-supplied 32-byte key** (never a hardcoded default; rotate before `2^32` random nonces). Bind full 32-byte SHA-256 AAD over canonical `{q, filters, size, intent, personalized, order_by, target_page}`. Pass visitor IDs via headers (`X-User-Pseudo-Id`), never URL query params. Cap `page * size < max_reranked_offset` (`400`/`120`/`300`) and fall back to `offset` on AAD failure or expired cursor.

## 3. Dual-Cache Architecture & Safe `attributionToken` Boundaries
- **Runtime Hygiene:** Cache OAuth credentials off the async event loop (`asyncio.to_thread`), share one pooled `httpx.AsyncClient` and fail-open `redis.asyncio` (with socket timeouts and `lifespan` `aclose()`), map `httpx.TimeoutException` -> HTTP `504`, upstream `401`/`403`/`404` -> `502`, and `400`/`422` -> `400`. Containerize with non-root `USER`, `HEALTHCHECK`, and `--factory` entrypoint.
- **Plane 1 (Hot Catalog Hydration):** Persistent Redis keys (no short TTL that causes unchanged items to vanish) + batched DB read-through + atomic Redis Lua monotonic `updated_at` CAS + delete propagation + `{**live, "id": doc_id, "rank": rank_idx}` merge order + fail-open on corrupt JSON. Filter `sold_out` at read time.
- **Plane 2 (Surge & Summary Cache) + `attributionToken` Rules:**
  - `WriteUserEvent` returns `HTTP 200` even when 500 users share one cached `attributionToken`, silently collapsing `N-1` clicks in offline training and analytics joins.
  - **Caching Matrix:**
    - Live catalog hydration (`MGET`): **Cache always** (persistent + CAS).
    - AI Overview summaries: **Cache on non-personalized discovery** (include `order_by` in key; guard `includeCitations` to `page == 0 and view != "hydrated"`).
    - Typeahead / non-personalized head search responses: **Cache ONLY after stripping `attributionToken`** (`sanitized.pop("attributionToken", None)`); keep logging genuine `userPseudoId`.
    - Personalized search responses: **Bypass response cache completely.**

## 4. Server-Side FinOps (`SearchRequest.searchAddonSpec`)
Classify intent server-side (never trust client billing flags) and enforce all 4 rules:
1. Requesting `summarySpec` or `session` forces Semantic add-on billing (`disableSemanticAddOn: false`).
2. Passing `session` alone triggers Generative Answer billing unless `disableGenerativeAnswerAddOn: true`.
3. `session` and `contentSearchSpec.summarySpec` are **mutually exclusive** (`INVALID_ARGUMENT`).
4. `disableKpiPersonalizationAddOn: true` disables both KPI reranking and personalization.
