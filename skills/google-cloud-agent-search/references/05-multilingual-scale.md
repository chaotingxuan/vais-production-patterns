# Reference 05: Multilingual Search at 100M–400M+ Scale

Load this reference when architecting large multilingual catalogs, provisioning per-language DataStores with `DataStore.languageInfo`, routing via `dataStoreSpecs`, solving cross-lingual candidate starvation, or fusing streams with weighted RRF.

## 1. Real Platform Boundaries (No "250M Per-DataStore Cap")
Document and storage quotas are enforced **per project per location**, NOT per DataStore:
- Default documents: `1M` (`STANDARD` trust) / `10M` (`HIGH`/`VERY_HIGH` in `global`/`us`/`eu`), adjustable via Cloud Quotas.
- Default indexed storage: `2 TiB` (`global`/`us`/`eu`), adjustable via Cloud Quotas.
- DataStores: `100` per project (`25` single-region), `500` org-level; max **`50` DataStores searched per `SearchRequest`** (after `dataStoreSpecs` pruning).
- Chunks: `1,000` per document (`100`–`500` tokens; allowlistable to `3,000`).
- Unstructured file size: `2.5 MB` plain text; `200 MB` decimal (`200,000,000` bytes) PDF/DOCX.

**Why partition by language anyway?** (1) Mitigate single-store language demotion for top 5–10 languages, (2) preserve minority-language ANN selectivity vs. attribute filtering over 400M vectors, (3) isolate per-language synonym Controls at identical `1x` query cost, and (4) isolate ingestion and schema blast radius.

## 2. Three Mandatory Provisioning Requirements
1. **`DataStore.languageInfo` is `v1beta`-only:** Stable `/v1/` rejects `languageInfo` with HTTP 400. Issue `CreateDataStore` to **`/v1beta/`**, poll every `CreateDataStore` LRO to `done: true` (checking `op.get("error")`), and then call `CreateEngine` and `:search` on **`/v1/`**. Note: `DataStore.languageInfo` is unset by default while serving catalog language defaults to `"en"`.
2. **Match `contentConfig` to payload shape:**
   - Structured-only JSONL (`structData` without `content`): MUST use `"contentConfig": "NO_CONTENT"` and omit `chunkingConfig` (`CONTENT_REQUIRED` rejects 100% of structured-only rows).
   - Unstructured PDFs/books: use `"contentConfig": "CONTENT_REQUIRED"` + `documentProcessingConfig.chunkingConfig.layoutBasedChunkingConfig` (`chunkSize: 500`, `includeAncestorHeadings: true`).
3. **Observed `ds-en` Embedding-Slot Asymmetry (subject to change):** Setting `languageInfo.languageCode = "en"` currently assigns an **English-only embedding slot**, whereas `es`/`fr`/`de`/`zh` and unset `other` receive the **multilingual embedding slot**. Non-English Mode 2 Query B searches over `[ds-en, ...]` query the multilingual slot and get **zero dense cross-lingual hits from `ds-en`**. To support bidirectional cross-lingual discovery (non-EN -> EN and EN -> non-EN), **omit `languageInfo` on `ds-en`** (leaving it on the multilingual slot) or route English through a translated leg.

## 3. Dual-Mode Serving Gateway & `dataStoreSpecs` Wire Rules
- **Numeric `PROJECT_NUMBER` required:** Every `dataStoreSpecs[].dataStore` path MUST use the numeric Google Cloud project number (`projects/123456789012/...`), NEVER string `PROJECT_ID`.
- **Mode 1 (In-Language Precision, ~85–90% traffic):** Single `SearchRequest` with `dataStoreSpecs = [native_ds]`. Physically prunes `N-1` DataStores at ingress, restores single-store fast path (re-enabling `orderBy` and `queryExpansionSpec`), at `1x` cost.
- **Mode 2 (Opt-In Cross-Lingual Discovery):** Parallel `asyncio.gather(..., return_exceptions=True)` over:
  - **Query A (Native):** `dataStoreSpecs = [native_ds]`
  - **Query B (International):** `dataStoreSpecs = [all other partitions]` (native excluded so zero-lexical foreign docs do not suffer Stage 1 candidate starvation against monolingual lexical+dense matches).
  - Degrade gracefully to Query A (`degraded: true`) if Query B times out.
  - **Multi-store guards:** Global `filter` fields must exist in every targeted DataStore's schema; omit `orderBy` and `queryExpansionSpec` on multi-store Query B; **reject `order_by` + `merge_mode="rrf"`** (fusing sorted Query A with relevance-ranked Query B is incoherent).

## 4. Merging Streams, Keying & Morphology
- **Key by full `document.name`** (or `(datastore_id, doc_id)`), NEVER bare `doc_id` (shared ISBNs/work IDs across language DataStores otherwise collide and drop foreign editions).
- **Never merge raw cosine scores across languages** (multilingual embeddings exhibit monolingual score shift: ~0.85–0.92 monolingual vs. ~0.72–0.78 cross-lingual).
  - **Default:** UI Separation (independent `pageToken` per tab/shelf).
  - **Single blended list:** Weighted RRF (`weight / (k + rank)`, deduplicating within each stream keeping best rank; e.g., `native=1.0`, `international=0.85`, `k=60`) with bounded over-fetching `top(offset + page_size)` rather than forwarding `pageToken` to both legs.
- **Morphology reality:** Agent Search preserves exact tokens at index time for EN/ES/FR/DE (index-time affix stemming only for select heavily inflected languages) and performs dynamic query-time stemming, lemmatization, decompounding, diacritic folding, CJK segmentation, and stopword optionalization. Priority order: `SearchRequest.languageCode` -> `DataStore.languageInfo` -> auto-detect (biased by DataStore language) -> `"en"`.
