# Part 5: Multilingual Dual-Mode Fanout Gateway for Google Cloud Agent Search

Companion code for **Part 5: Architecting Multilingual Agent Search at 400M+ Scale**.

## What This Module Demonstrates
1. **Per-Language DataStore Provisioning (`src/provision_datastores.py`)**:
   - Calls **`/v1beta/`** for `CreateDataStore` (required because `DataStore.languageInfo` is `v1beta`/`v1alpha`-only, not present in stable `v1`) and **`/v1/`** for `CreateEngine`, polling every `CreateDataStore` LRO to `done: true` before creating the Engine.
   - Defaults to `contentConfig="NO_CONTENT"` so structured catalog files like `data/synthetic_catalog.jsonl` import cleanly (pass `--content-config CONTENT_REQUIRED` for unstructured PDF/book corpora with `layoutBasedChunkingConfig`).
   - Preserves multilingual dense embeddings on `library-ds-en` by default (omitting `languageInfo="en"`, which otherwise assigns an English-only embedding slot that returns zero dense Mode 2 candidates for non-English users).
2. **Mode 1 — In-Language Precision (`src/gateway.py`)**: Scopes `dataStoreSpecs` (using numeric **`GCP_PROJECT_NUMBER`**, as required by `search_service.proto`) to a single language partition at ingress so Agent Search skips the remaining `N-1` DataStores and runs the single-DataStore fast path (preserving `orderBy` and `queryExpansionSpec`).
3. **Mode 2 — Cross-Lingual Dual Fanout (`src/gateway.py`)**: Issues two parallel async `SearchRequest` calls over cached off-loop OAuth credentials and a pooled `httpx.AsyncClient`, with `return_exceptions=True` partial-failure isolation, `order_by` + `rrf` safety validation, and full `document.name` keying so identical ISBNs across language stores never collide.
4. **Weighted Reciprocal Rank Fusion (`src/rrf.py`)**: Deduplicates within each stream (keeping best rank) and blends native and international streams by rank position rather than raw embedding cosine scores when a unified feed is required.

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests (no GCP project required)
pytest -v

# Preview Discovery Engine v1beta (DataStore) + v1 (Engine) provisioning REST calls
GCP_PROJECT_ID=my-gcp-project GCP_PROJECT_NUMBER=123456789012 python3 -m src.provision_datastores --dry-run
```

## Environment Variables
| Variable | Default | Description |
| :--- | :--- | :--- |
| `GCP_PROJECT_ID` | `your-gcp-project-id` | Target Google Cloud project ID (for `X-Goog-User-Project` and provisioning) |
| `GCP_PROJECT_NUMBER` | `123456789012` | **Numeric** GCP project number (required inside `dataStoreSpecs[].dataStore`) |
| `AGENT_SEARCH_LOCATION` | `global` | Discovery Engine location (`global`, `us`, `eu`) |
| `AGENT_SEARCH_ENGINE_ID` | `global-library-engine` | Multi-DataStore Search Engine ID |
| `AGENT_SEARCH_SERVING_CONFIG_ID` | `default_search` | ServingConfig ID |
| `AGENT_SEARCH_TIMEOUT_SECONDS` | `5.0` | HTTP timeout per search request |
