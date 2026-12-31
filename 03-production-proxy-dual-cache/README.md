# Part 3: Production Search Proxy & Dual-Cache Serving for Google Cloud Agent Search

Companion code for **Part 3: The Production Proxy Pattern for Agent Search: Pagination, Dual-Cache & FinOps**.

## What This Module Demonstrates
1. **Drop-In Ranked-IDs Facade (`src/app.py`, `schema_retrievable_minimal.json`)**: Unifies legacy endpoints onto one Discovery Engine `v1` `:search` call with filter-literal escaping against injection, pooled async HTTP/ADC transport, and schema-level `retrievable=false` guidance (noting that structured DataStores serving managed AI Overviews must keep compact grounding fields `title`/`description` `retrievable=true`, and `c.<field>` numeric ranking signals must stay `retrievable=true`).
2. **Fail-Closed AEAD HATEOAS Pagination (`src/pagination.py`)**: Requires an explicit 32-byte `PROXY_CURSOR_SECRET_B64` key (no insecure production default), binds full 32-byte SHA-256 query parameters + `target_page` + `personalized` in AES-256-GCM AAD, checks the 72-hour cursor TTL, and guards against crossing the observed Stage 2 neural reranking cliff (`offset < 400` Structured, `< 120` Unstructured/Chunking, `< 300` Blended).
3. **Async Dual-Cache Serving, Read-Through & `attributionToken` Hygiene (`src/cache.py`, `src/cdc_consumer.py`)**: Wires `redis.asyncio` with fail-open degradation, persists Plane 1 live catalog hydration with optional batched DB read-through + monotonic `updated_at` CAS + delete handling, caches non-personalized AI summaries (`summary_ttl_seconds`), bypasses shared cache for personalized traffic (passing user IDs via `X-User-Pseudo-Id` header), and strips `attributionToken` on shared cache hits.
4. **Server-Side Configurable Pricing Switches (`src/finops.py`)**: Classifies intent server-side and controls add-on billing dynamically using public `v1` `SearchRequest.searchAddonSpec`.

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run unit & FastAPI integration tests (no GCP project or Redis server required)
pytest -v

# Start local proxy (generate a 32-byte base64 key first)
export PROXY_CURSOR_SECRET_B64=$(python3 -c 'import os,base64; print(base64.urlsafe_b64encode(os.urandom(32)).decode())')
GCP_PROJECT_ID=my-gcp-project uvicorn src.app:get_app --factory --reload --port 8080
```
