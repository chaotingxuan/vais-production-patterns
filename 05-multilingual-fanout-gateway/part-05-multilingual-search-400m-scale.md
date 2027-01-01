#### GOOGLE CLOUD AGENT SEARCH: PRODUCTION BEST PRACTICES · PART 5 OF 5

# Architecting Multilingual Agent Search at 400M+ Scale

*Why a single multilingual DataStore degrades recall, morphology, and minority-language ranking at scale, and how language-partitioned DataStores with a dual-mode fanout gateway address all three.*

> **Series: Google Cloud Agent Search: Production Best Practices**
> - Part 1: Google Cloud Agent Search + AI Overviews: API Patterns Beyond the Quickstart
> - Part 2: Hybrid Ingestion in Agent Search: Batch vs. Streaming Without Race Conditions
> - Part 3: The Production Proxy Pattern for Agent Search: Pagination, Dual-Cache & FinOps
> - Part 4: Test-Driven Agent Search: Benchmarks, LLM Judges & Safe Rank Tuning
> - **Part 5 (This Post): Architecting Multilingual Agent Search at 400M+ Scale**
>
> *Disclaimer: Views and reference patterns here are my own and do not necessarily represent the views of Google. All examples use anonymized reference architectures and public Google Cloud Discovery Engine v1/v1beta APIs. Companion code is open-sourced in [`vais-production-patterns/05-multilingual-fanout-gateway/`](https://github.com/chaotingxuan/vais-production-patterns/tree/main/05-multilingual-fanout-gateway).*

---

## The Hidden Failure Mode of Global Hybrid Search

Suppose you are migrating a 400-million-document digital library (spanning books, research papers, and long-form PDFs in 50+ languages) from a self-managed Elasticsearch cluster onto **[Agent Search](https://docs.cloud.google.com/generative-ai-app-builder/docs)** on Gemini Enterprise Agent Platform (Google Cloud Agent Search).

The obvious starting design is a single DataStore. You tag each document with a `language_code` attribute (`en`, `es`, `fr`, `de`, `zh`), ingest the corpus into one index, and rely on multilingual embeddings for cross-lingual discovery. For smaller catalogs, that design works cleanly.

Once you push past tens of millions of documents across dozens of languages, three subtle failure modes show up in production:

1. **Single-DataStore language demotion:** Every DataStore carries a single `DataStore.languageInfo` setting (configured via the [Discovery Engine REST API](https://docs.cloud.google.com/generative-ai-app-builder/docs/reference/rest) **`v1beta`**; left unset by default, while the serving catalog language defaults to `"en"`). Non-English documents inside an English-default store face retrieval-time language demotion and English-biased language detection, even when you pass `filter: "language_code = 'es'"`.
2. **Cross-lingual candidate starvation:** When someone searches in English across a mixed-language corpus, English documents match on *both* lexical keywords and dense vectors. Conceptually identical Spanish or Chinese documents match *only* on dense vectors, with zero lexical overlap. They get cut in Stage 1 before the Stage 2 neural reranker evaluates them.
3. **Operational blast radius:** A single schema change or full re-index across 400M documents serializes ingestion for all languages at once.

This post breaks down why those three problems happen in Google Cloud Agent Search, debunks two persistent myths (the "250M per-DataStore cap" and "Agent Search does not stem or lemmatize"), calls out an **English-only vs. multilingual embedding slot asymmetry**, and walks through a **Language-Partitioned Multi-DataStore + Dual-Mode Fanout Gateway** architecture with runnable Python code.

---

## Debunking the "250M Per-DataStore Cap" Myth

Before choosing a topology, verify the actual Discovery Engine quotas. Many architecture decks still cite a hard "250M documents per DataStore" ceiling as the primary reason to shard by language.

That limit does not exist as a per-DataStore cap. In Google Cloud Agent Search, document and storage ceilings are enforced **per project per location** (defaulting to **1M documents** for `STANDARD`-trust projects and **10M documents** / **2 TiB** in `global`/`us`/`eu` for `HIGH`/`VERY_HIGH`-trust projects, adjustable via [Cloud Quotas](https://docs.cloud.google.com/docs/quotas)). Splitting 400M documents across eight DataStores in the same project will **not** bypass project quota. You still need a Cloud Quotas adjustment either way.

Here are the actual platform boundaries that shape a 400M+ multilingual design:

| Limit / Boundary | Default Value | Override / Ceiling | Scope |
| :--- | :--- | :--- | :--- |
| Document count | 1M (`STANDARD` trust); 10M (`HIGH`/`VERY_HIGH` in `global`/`us`/`eu`) | Adjustable via Cloud Quotas | Per project per location |
| Total indexed storage | 2 TiB (`global`/`us`/`eu`) | Adjustable via quota override | Per project per location |
| DataStores per project / org | 100 per project (`global`/`us`/`eu`; 25 single-region) | 500 organization-level quota | Project / Organization |
| DataStores searched per request | 50 (after `dataStoreSpecs` pruning) | Allowlistable higher | Per `SearchRequest` |
| Chunks per document | 1,000 chunks (100–500 tokens each) | Allowlistable to 3,000 | Per document |
| Unstructured file size | 2.5 MB plain text; 200 MB decimal (`200,000,000` bytes) PDF/DOCX | Adjustable per DataStore | Per imported file |

If quotas are project-level, why partition by language at all? Four concrete engineering reasons make language-partitioned DataStores attached to one unified Multi-DataStore Search Engine far stronger at 400M+ scale:

1. **Mitigating single-DataStore language demotion:** Dedicated non-English partitions set `DataStore.languageInfo.languageCode` (`es`, `fr`, `de`, `zh` via `v1beta`), aligning catalog language and retrieval scoring to that partition's native language.
2. **Vector index selectivity for minority languages:** Filtering `"language_code = 'de'"` inside a 400M-document store forces attribute filtering over a massive index where German might be only 3% of vectors, degrading approximate nearest-neighbor recall. Scoping to a dedicated German partition avoids that intersection completely.
3. **Synonym control isolation at identical query cost:** Each partition can carry its own per-language synonym Controls (note that embedding model selection is automatic based on `languageInfo`, not a user-selectable knob), while Agent Search bills **1 search request per `SearchRequest`** whether an engine attaches 1 DataStore or 10.
4. **Ingestion and schema blast-radius isolation:** Partitioning the top 5–10 languages into dedicated DataStores (`library-ds-en`, `library-ds-es`, `library-ds-fr`, `library-ds-de`, `library-ds-zh`) plus one shared long-tail store (`library-ds-other`) lets each language run independent bulk syncs and schema updates without locking the other 350M documents.

---

## Why Hybrid Search Starves Cross-Lingual Results

Understanding why cross-lingual search fails in a single mixed pool requires looking at the multi-stage retrieval funnel:

![Figure 1: Stage 1 Cross-Lingual Candidate Starvation in a Mixed-Language DataStore](../diagrams/part5_stage1_cross_lingual_starvation.png)
*Figure 1: In a single mixed-language DataStore, monolingual documents score high on both lexical and dense channels while zero-lexical foreign documents absorb a steep Stage 1 penalty and are truncated before Stage 2 neural reranking.*

Standard hybrid text search merges candidates from a lexical retrieval channel and a dense semantic vector channel with **no reserved quota for dense-only matches**. In Stage 1 lightweight scoring, candidates are scored using a multiplicative combination of lexical relevance and an embedding boost — and documents whose lexical score drops to near zero absorb a steep zero-lexical penalty before the candidate pool is truncated down to roughly **120–400 documents** (depending on DataStore/Engine type; see Part 3) for Stage 2 neural reranking.

When an English query runs against a mixed pool containing millions of English documents:
- Hundreds of English documents accumulate strong lexical *and* dense scores.
- A conceptually spot-on Chinese or Spanish textbook gets a strong dense score, `0.0` lexical overlap, and a zero-lexical penalty.
- By the time Stage 1 truncates to the top few hundred candidates, those slots are filled by English matches. The multilingual neural reranker does not get a chance to promote the foreign edition.

---

## The Architecture: Dual-Mode Serving Gateway + `dataStoreSpecs`

You do not need an external translation API or a custom vector database to fix this. You can put a lightweight **Dual-Mode Serving Gateway** (with cached off-loop OAuth credentials and a single pooled `httpx.AsyncClient`) in front of a single Multi-DataStore Search Engine:

![Figure 2: Language-Partitioned Multi-DataStore Engine with Dual-Mode Serving Gateway](../diagrams/part5_dual_mode_fanout_gateway.png)
*Figure 2: Mode 1 prunes to a single partition at 1× cost; Mode 2 dispatches Query A (native) and Query B (non-native) in parallel and returns both streams back to the Dual-Mode Gateway for UI Separation or Weighted RRF.*

### Mode 1: In-Language Precision (85–90% of Traffic)

Most reading sessions stay in one language. When a reader searches within their active locale, the gateway sends a **single `SearchRequest`** with `dataStoreSpecs` restricted to that one language partition.

> **Wire-Contract Requirement (`PROJECT_NUMBER`, not `PROJECT_ID`):** Per public `search_service.proto`, each resource path inside `dataStoreSpecs[].dataStore` **must use your numeric Google Cloud project number** (`projects/123456789012/...`). Project ID strings are not supported in that field.

```json
{
  "query": "distributed systems reliability",
  "pageSize": 20,
  "languageCode": "en-US",
  "queryExpansionSpec": { "condition": "AUTO" },
  "dataStoreSpecs": [
    {
      "dataStore": "projects/123456789012/locations/global/collections/default_collection/dataStores/library-ds-en"
    }
  ]
}
```

Passing a single DataStore in `dataStoreSpecs` delivers two non-obvious benefits over filtering a monolithic store with `filter: "language_code = 'en'"`:

1. **Physical partition pruning at engine ingress:** When `dataStoreSpecs` resolves to one DataStore, the serving layer skips loading and querying the other `N-1` DataStores entirely.
2. **Single-DataStore fast path restored:** Because only one partition is active, Agent Search skips multi-DataStore blending overhead and **re-enables single-store features** such as `orderBy` and `queryExpansionSpec`.

In practice, Mode 1 runs at **~180–220 ms p95**, incurs **1× query cost**, and avoids foreign-language noise.

### Mode 2: Opt-In Cross-Lingual Discovery (Dual Parallel Fanout)

When a reader toggles **"Search Across Languages"** (or explores international editions), the gateway dispatches two asynchronous requests in parallel using `asyncio.gather(..., return_exceptions=True)`:

- **Query A (Native):** `dataStoreSpecs` = `[library-ds-en]`
- **Query B (International):** `dataStoreSpecs` = `[library-ds-es, library-ds-fr, library-ds-de, library-ds-zh, library-ds-other]`

Because native-language documents are absent from Query B's search space, foreign documents do not compete against monolingual lexical matches. Using `return_exceptions=True` also lets a Query B timeout degrade gracefully to Query A's valid native hits (`degraded: true`) rather than failing the whole page.

*(Note on multi-store filters: if you attach a global `filter` expression to Mode 2, every referenced field must exist in the schema of every targeted DataStore. Also avoid combining `order_by` with `merge_mode="rrf"` in Mode 2: since Query B drops `orderBy`, fusing a sorted Query A with a relevance-ranked Query B produces incoherent rankings; `src/gateway.py` guards against this explicitly.)*

> **Embedding-Slot Asymmetry (`languageCode="en"` vs. Multilingual — Observed Behavior, Subject to Change):** Setting `languageInfo.languageCode = "en"` currently places `library-ds-en` on an **English-only embedding slot**, whereas `es`/`fr`/`de`/`zh` and unset `other` receive the **multilingual embedding slot**. When a Spanish, French, German, or Chinese reader runs Mode 2 Query B across `[library-ds-en, ...]`, multilingual blended retrieval queries the multilingual slot only, yielding **zero dense cross-lingual hits from `library-ds-en`**. To support bidirectional cross-lingual discovery (non-English to English as well as English to non-English), leave `library-ds-en` on the multilingual embedding slot (omitting `languageInfo` on `library-ds-en`, which is the default in `src/provision_datastores.py`) or route English through a dedicated translated leg.

---

## Merging Two Streams: UI Separation vs. Weighted RRF (and Pagination)

Once Query A and Query B return back to the Dual-Mode Gateway, do **not** sort both lists together by raw embedding similarity score. Multilingual embedding models exhibit a consistent **monolingual score shift**: an English query matched against an English book typically scores around `0.85–0.92`, while the same English query matched against an equally relevant Chinese or Spanish book scores around `0.72–0.78`. Raw score merging pushes foreign results toward the bottom.

Also key documents by their globally unique **`document.name`** (or `(datastore_id, doc_id)`) rather than bare `doc_id`. Because `Document.id` is unique only per DataStore, stripping `document.name` collapses shared ISBNs or work IDs across language editions into one entry and drops the foreign edition.

| Dimension | Strategy A: UI Separation (Recommended) | Strategy B: Weighted Reciprocal Rank Fusion (RRF) |
| :--- | :--- | :--- |
| **Reader experience** | Clear and self-explanatory (e.g., primary list plus "Related International Editions" shelf or tabs). | Single unified list; requires visible language badges so foreign titles do not surprise readers. |
| **Score calibration** | None required; each stream keeps its native neural reranker order. | Rank-based (`weight / (k + rank)`), immune to cross-lingual cosine shift. |
| **Mode 2 Pagination** | **Straightforward:** Each tab maintains its own independent `pageToken`. | **Bounded over-fetch:** Forwarding `offset`/`pageToken` to both legs corrupts global RRF order; over-fetch `top(offset + page_size)` up to a page cap before fusing. |
| **Typical fit** | Consumer libraries, book catalogs, media portals. | Academic research, patent search, legal discovery. |

When product requirements call for a single blended feed, weighted RRF (`src/rrf.py`) deduplicates within each stream (keeping the top rank) and fuses by rank position alone:

```python
for stream_name, docs in streams.items():
    weight = weights.get(stream_name, 1.0)
    best_in_stream: dict[str, tuple[int, RankedDocument]] = {}
    for idx, doc in enumerate(docs, start=1):
        rank = doc.native_rank if doc.native_rank > 0 else idx
        key = doc.canonical_key  # full document.name prevents cross-store ISBN collisions
        if key not in best_in_stream or rank < best_in_stream[key][0]:
            best_in_stream[key] = (rank, doc)
    for key, (rank, doc) in best_in_stream.items():
        scores[key] = scores.get(key, 0.0) + (weight / (k + rank))
```

Tuning `native_weight=1.0` against `international_weight=0.85` (with `k=60`) gives native-language top hits gentle priority while still surfacing rank-1 international matches inside the top 3–5 slots.

---

## Debunking the Tokenization Myth and Provisioning DataStores via `v1beta`

Teams migrating from Elasticsearch often ask: *"Where do I configure Snowball stemmers, lemmatizers, and stopword lists per language in Google Cloud Agent Search?"* Because there are no user-facing analyzer knobs in the schema, a persistent myth circulates that Agent Search does no stemming or lemmatization at all.

The reality is more nuanced and directly tied to why per-language DataStores matter:

- **At index time:** For major Western European languages (English, Spanish, French, German), Agent Search avoids destructive index-time stemming so exact phrases and proper nouns stay intact. It applies case folding, punctuation splitting, diacritic folding (for non-CJK languages), compound word splitting (including German, Dutch, English, and Nordic languages), and CJK word segmentation, while keeping stopwords in the index for phrase matching. Only a small set of heavily inflected languages (such as Greek, Czech, Turkish, Polish, Ukrainian, Finnish, Icelandic, and Estonian) apply index-time affix stemming. Exact filter attributes (`language_code`, `category`) remain untokenized and case-sensitive.
- **At query time:** Agent Search performs morphological expansion dynamically, running stemming, lemmatization, compound splitting and joining, diacritic variants, and stopword optionalization (marking stopwords optional so omitting them does not drop a document while matching them boosts proximity).

So why does morphology often *look* broken when teams test Spanish or German queries in a single multilingual DataStore?

Because query understanding resolves language in a strict priority order: `SearchRequest.languageCode`, then `DataStore.languageInfo`, then auto-detected query language (biased by DataStore language), then `"en"`. While `SearchRequest.languageCode` takes priority for query-understanding language, **catalog language and LangId bias still fall back to `DataStore.languageInfo`**. In an English-default store, omitting `languageCode` routes Spanish or German queries through English lemmatizers, and even with `languageCode` set, non-English documents remain subject to catalog-language demotion.

### Three Provisioning Requirements (`v1beta`, `contentConfig`, and `ds-en` Embedding Slot)

When provisioning per-language DataStores (`src/provision_datastores.py`), watch three verified API requirements:

1. **`DataStore.languageInfo` is `v1beta`-only:** Stable `/v1/` rejects `languageInfo` with HTTP 400. Issue `CreateDataStore` against **`/v1beta/`**, poll each `CreateDataStore` Long-Running Operation to `done: true` (checking `op.get("error")`), and then call `CreateEngine` and `:search` on stable **`/v1/`**.
2. **Match `contentConfig` to your document shape:** Structured JSONL catalogs like `data/synthetic_catalog.jsonl` (which contain `structData` without a `content` blob) require **`contentConfig: "NO_CONTENT"`** (and must omit `chunkingConfig`). Importing structured-only JSONL into a `CONTENT_REQUIRED` store fails validation on all rows. Use `CONTENT_REQUIRED` plus `layoutBasedChunkingConfig` (`chunkSize: 500`, `includeAncestorHeadings: true`) only when ingesting raw unstructured PDFs or books.
3. **Keep `library-ds-en` on multilingual embeddings for bidirectional Mode 2:** Omit `languageInfo` on `library-ds-en` (default in `src/provision_datastores.py`) so non-English readers still receive dense cross-lingual hits from English books. *(Note also that `library-ds-other` with unset `languageInfo` defaults catalog language to `"en"`, and passing `languageCode` on Mode 2 Query B still applies retrieval language demotion across mismatched languages; partitioning minimizes demotion for major languages rather than eliminating it globally.)*

```python
def build_datastore_body(
    datastore_id: str,
    language_code: str,
    *,
    content_config: str = "NO_CONTENT",
    english_multilingual_embeddings: bool = True,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "displayName": f"Global Library ({language_code.upper()})",
        "industryVertical": "GENERIC",
        "solutionTypes": ["SOLUTION_TYPE_SEARCH"],
        "contentConfig": content_config,
    }
    if content_config == "CONTENT_REQUIRED":
        body["documentProcessingConfig"] = {
            "chunkingConfig": {
                "layoutBasedChunkingConfig": {
                    "chunkSize": 500,
                    "includeAncestorHeadings": True,
                }
            }
        }
    if language_code != "other" and not (language_code == "en" and english_multilingual_embeddings):
        body["languageInfo"] = {"languageCode": language_code}  # POST to /v1beta/dataStores
    return body
```

---

## Topology Comparison: Single Store vs. Language-Partitioned Dual Fanout

| Dimension | Single Multilingual DataStore (`filter="language_code=..."`) | Language-Partitioned Multi-DataStore + Dual-Mode Gateway |
| :--- | :--- | :--- |
| **Language demotion** | High risk: non-English docs demoted inside `"en"` default store. | Minimized on dedicated major partitions via `v1beta` `DataStore.languageInfo` *(note `other` defaults to `"en"` and Mode 2 Query B retains cross-language demotion)*. |
| **Query-time morphology** | Fragile: falls back to English lemmatizers if `languageCode` is omitted. | Native stemming, lemmatization, and stopword handling per dedicated partition. |
| **Cross-lingual recall** | Severe Stage 1 starvation when monolingual matches exist. | Resolved: Query B evaluates foreign partitions in an isolated pool *(keep `ds-en` on multilingual slot for non-EN to EN)*. |
| **Minority-language ANN recall** | Degraded by attribute filtering over a 400M-doc index. | High selectivity within dedicated language partitions. |
| **Blast radius and ingestion** | One schema change or full re-index impacts all 400M docs. | Independent ingestion queues and schema lifecycles per language. |
| **Query latency (p95)** | ~250–350 ms | Mode 1: ~180–220 ms (1× cost); Mode 2: ~300–350 ms parallel (2× cost on opt-in). |
| **Project quota impact** | Still requires Cloud Quotas increase above 1M/10M docs & 2 TiB. | Same project-level quota increase required (partitioning is for quality and ops, not quota bypass). |

---

## 4 Takeaways for Production Search Teams

1. **Partition for language quality and blast radius, not quota bypass:** Document and storage quotas are project-level. File your Cloud Quotas request early, provision dedicated non-English DataStores via **`/v1beta/`** (polling LROs before `CreateEngine`), match `NO_CONTENT` vs. `CONTENT_REQUIRED` to your payload, and keep `library-ds-en` on multilingual embeddings if non-English readers need dense cross-lingual discovery into English.
2. **Use `dataStoreSpecs` (with numeric `GCP_PROJECT_NUMBER`) instead of `filter` for language routing:** Passing a single DataStore in `dataStoreSpecs` prunes all other partitions at ingress, runs the single-store fast path, and keeps `orderBy` and `queryExpansionSpec` active at 1× query cost.
3. **Isolate cross-lingual candidates with resilient parallel dual fanout:** Exclude the reader's native partition from Query B so zero-lexical foreign documents reach Stage 2 neural reranking intact, run both legs over a pooled async client with `return_exceptions=True`, and key documents by full `document.name`.
4. **Do not sort monolingual and cross-lingual streams by raw cosine score:** Default to UI separation (independent `pageToken`s per tab), or use within-stream deduplicated weighted RRF (with bounded over-fetching and no `orderBy` mixing) when a single blended list is required.

---

## Next Steps

- **Run the companion code:** Explore the `v1beta`/`v1` provisioning scripts, pooled async dual-mode gateway, weighted RRF utilities, synthetic 5-language catalog fixtures, and `pytest` suite in [`vais-production-patterns/05-multilingual-fanout-gateway/`](https://github.com/chaotingxuan/vais-production-patterns/tree/main/05-multilingual-fanout-gateway).
- **Architect multilingual scale with our Agent Skill:** Before provisioning multi-region DataStores or cross-lingual embedding slots (`ds-en`), equip your AI coding assistant with our open-standard skill (`npx skills add chaotingxuan/vais-production-patterns -a antigravity`). It guides your agent through Part 5's exact single-store routing rules, language partitioning gotchas, and multi-tenant isolation best practices.
- **Review the official docs:** Check the [Agent Search documentation](https://docs.cloud.google.com/generative-ai-app-builder/docs), the [Discovery Engine REST API reference](https://docs.cloud.google.com/generative-ai-app-builder/docs/reference/rest), and [Cloud Quotas documentation](https://docs.cloud.google.com/docs/quotas).
- **Explore the full series:** Return to **Part 1: Google Cloud Agent Search + AI Overviews: API Patterns Beyond the Quickstart** or browse all five modules in the [`vais-production-patterns`](https://github.com/chaotingxuan/vais-production-patterns) repository.
