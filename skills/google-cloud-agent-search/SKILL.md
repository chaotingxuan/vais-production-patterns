---
name: google-cloud-agent-search
description: >-
  Architect, implement, audit, and debug Google Cloud Agent Search (Discovery Engine v1 and v1beta)
  production solutions. Use when writing or reviewing SearchService (:search),
  ConversationalSearchService (:answer, :streamAnswer), DocumentService (ImportDocuments,
  UpdateDocument, DeleteDocument, PurgeDocuments), SchemaService (JSON Schema 2020-12), custom
  ranking (RANK_BY_FORMULA, rankSignals), production proxies (pagination, dual-cache,
  attributionToken, searchAddonSpec FinOps), or multilingual multi-DataStore engines (v1beta
  DataStore.languageInfo, dataStoreSpecs, RRF). Always run the bundled deterministic validator
  scripts before finalizing schemas, formulas, import plans, or REST payloads.
license: Apache-2.0
---

# Google Cloud Agent Search — Production Patterns & Wire-Contract Guardrails

Use this skill whenever designing, writing, auditing, or debugging **Google Cloud Agent Search** (**Agent Search on Gemini Enterprise Agent Platform**, `discoveryengine.googleapis.com` `v1` / `v1beta`) code, schemas, ranking formulas, ingestion pipelines, proxies, or multilingual architectures.

> *Disclaimer: Open-source community skill (Apache 2.0) based on public Discovery Engine `v1` / `v1beta` APIs and anonymized production engineering patterns. Serving behaviors marked "observed" are subject to change across platform releases.*

---

## Mandatory Workflow

1. **Identify the task area** and read ONLY the matching `references/*.md` file(s) below before writing code or configs.
2. **Apply the Top 15 Wire-Contract & Production Guardrails** below to avoid common LLM hallucinations.
3. **Run the matching bundled CLI validator(s)** in `scripts/` (100% local, Python 3.10+ stdlib-only, zero network calls) against every generated JSON Schema, `RANK_BY_FORMULA` expression, ingestion plan, or REST payload before concluding. *(Note: all `references/*.md` and `scripts/*.py` paths below are relative to this skill's root directory, not the user's workspace root.)*

---

## Task Router (Progressive Disclosure)

| Task Area | Load Reference | Run Bundled Validator *(relative to skill root)* |
| :--- | :--- | :--- |
| `:search`, `:answer`, `:streamAnswer`, AI Overviews, citations, skipped reasons, language precedence, `searchAddonSpec` | `references/01-api-and-answers.md` | `python3 scripts/check_wire_payload.py --endpoint search\|answer\|stream_answer <file.json>` |
| `ImportDocuments` (BigQuery/GCS/Inline), `UpdateDocument`, `DeleteDocument`, quotas, batch/streaming races, schema resets | `references/02-hybrid-ingestion.md` | `python3 scripts/check_import_plan.py <plan.json>` |
| Production search proxy, `retrievable: false`, stateless AEAD pagination, 3-tier reranker cliffs, Redis dual-cache, `attributionToken`, FinOps | `references/03-production-proxy.md` | `python3 scripts/check_wire_payload.py --endpoint search <file.json>` + `scripts/audit_schema.py` |
| JSON Schema 2020-12 audits, field weights, quotas, `RANK_BY_FORMULA` expressions, `rankSignals`, NDCG@10 & MRR@10 eval gates | `references/04-schema-and-ranking.md` | `python3 scripts/audit_schema.py <schema.json> --formula-fields c.score` + `python3 scripts/validate_formula.py -e "<expr>"` |
| Multilingual 100M–400M+ catalogs, `/v1beta/` `DataStore.languageInfo`, `dataStoreSpecs`, `ds-en` embedding slot, dual fanout & RRF | `references/05-multilingual-scale.md` | `python3 scripts/check_wire_payload.py --endpoint create_datastore --api-version v1beta <file.json>` |

---

## Top 15 Common LLM Hallucinations (Never Generate)

1. **DO NOT nest `groundingSpec` inside `answerGenerationSpec`** or pass `"LOW"`/`"HIGH"`.
   -> Put `groundingSpec` at the **top level** of `AnswerQueryRequest` with `"FILTERING_LEVEL_LOW"` or `"FILTERING_LEVEL_HIGH"`.
2. **DO NOT pass bare floats or wrong outer keys in `SearchRequest.relevanceFilterSpec`.**
   -> Outer fields are `keywordSearchThreshold` and `semanticSearchThreshold`, each wrapping a `RelevanceThresholdSpec` object (`{"relevanceThreshold": "LOW"}` or `{"semanticRelevanceThreshold": 0.25}`).
3. **DO NOT pass bare `{"document": "..."}` in `searchSpec.searchResultList`** or expect `Answer.State == "SKIPPED"`.
   -> Reuse Step 1 via `session` (`.../sessions/-`) + `query.queryId` + matching `query.text` (or pass `unstructuredDocumentInfo` with inline `extractiveSegments`/`documentContexts`, or `chunkInfo`). Check `answerSkippedReasons` even when `state == "SUCCEEDED"`.
4. **DO NOT send `searchAddonSpec`, `queryExpansionSpec`, or `orderBy` on multi-DataStore blended searches** (HTTP 400), and **DO NOT use `v1beta` `PersonalizationSpec`** to stop billing.
   -> Use `SearchRequest.searchAddonSpec` on single-DataStore Configurable Pricing engines; remember generative answers force Semantic billing, `session` alone triggers LLM billing unless `disableGenerativeAnswerAddOn: true`, and `session` + `summarySpec` are mutually exclusive.
5. **DO NOT send `maxRephraseSteps > 1` on `:streamAnswer` (or `> 5` on `:answer`)** or rely on `SearchRequest.languageCode` for answer language.
   -> Always set `summarySpec.languageCode` (`:search`) or `answerGenerationSpec.answerLanguageCode` (`:answer`/`:streamAnswer`) explicitly, and slice citation offsets on **UTF-8 bytes**.
6. **DO NOT invent `PatchDocument`, combine `allowMissing=true` with `updateMask`, or pass invalid `updateMask` paths.**
   -> Use `UpdateDocument` (HTTP `PATCH`). `allowMissing=true` + `updateMask` silently disables upsert and returns `NOT_FOUND` on missing docs; `updateMask` accepts **only `id`, `aclInfo`, `structData`, `jsonData`** (top-level only).
7. **DO NOT split a `FULL` `ImportDocuments` across batches, overlap `FULL` and `INCREMENTAL` LROs, or pass `idField`/`autoGenerateIds` on incompatible schemas.**
   -> Size imports by byte/file limits (`128 GiB` BQ, `100` URI patterns / `1,000 × 2 GiB` structured GCS, decimal `200 MB` unstructured GCS, `100` Inline). `idField`/`autoGenerateIds` are `custom`-only on `BigQuerySource`, valid on `custom`/`csv`/`avro`/`content-with-faq-csv` on `GcsSource`, and never allowed on `InlineSource`.
8. **DO NOT delete a DataStore to change an immutable schema field type**, and **DO NOT omit JSON Schema 2020-12 root keys**.
   -> Every schema needs `"$schema": "https://json-schema.org/draft/2020-12/schema"` and `"type": "object"`. Run `PurgeDocuments(force=true)` -> poll LRO to `done: true` -> `DeleteSchema` -> `CreateSchema` -> `ImportDocuments` to preserve `UserEvents`.
9. **DO NOT expect HTTP `$fields` to save backend latency**, and **DO NOT mark grounding or formula fields `retrievable: false`**.
   -> Use schema `"retrievable": false` for backend savings, while keeping compact grounding fields (`title`, `description`) `retrievable: true` if serving managed AI Overviews, and keeping top-level numeric `c.<field>` signals `retrievable: true` for `RANK_BY_FORMULA`.
10. **DO NOT reuse a cached `attributionToken` across visitors** or treat `nextPageToken` as encrypted/validated.
    -> Bypass search response cache for personalized traffic; strip `attributionToken` on shared non-personalized cache hits; wrap `nextPageToken` in AEAD (AES-256-GCM) with full SHA-256 query+page+personalized AAD; cap deep pagination before observed Stage 2 reranker cliffs (`400` Structured, `120` Unstructured, `300` Blended).
11. **DO NOT put `"weight"`, `"searchable"`, or explicit `"indexable"` (even `false`) on `keyPropertyMapping` fields**, and **DO NOT put annotations on `object` or outer `array` nodes**.
    -> Outer array exception: `"keyPropertyMapping": "embedding_vector"` **paired with a positive integer `"dimension"`** (and `items.type == "number"`). Single-concept pooling applies to **both** `"weight": "high"` and `"weight": "very_high"` (keep verbose prose at `"default"`). Enforce separate caps: `50` indexable, `50` searchable, `50` retrievable, `10` `prefixMatchable`, `10` `partialMatchable`, `3` `saytCompatible`, `1,000` total nodes (including `derived_properties`).
12. **DO NOT omit `rankingExpressionBackend="RANK_BY_FORMULA"`**, and **DO NOT invert 1-based ascending rank signals or pass negatives to `log()`**.
    -> Negate `default_rank`/`base_rank`, `topicality_rank`, `pctr_rank`, `freshness_rank` (and media rank signals) as `-1.0 * default_rank`, `rr(-1.0 * default_rank, 2.0)`, or `-1.0 * log(default_rank)` (never `log(-1.0 * default_rank)` or `-1.0 * rr(-1.0 * default_rank, 2.0)`). Observed runtime: `is_nan(x)` returns `1.0` when NaN, `0.0` otherwise.
13. **DO NOT send `DataStore.languageInfo` to `/v1/`** or import structured-only JSONL into `CONTENT_REQUIRED`.
    -> POST `CreateDataStore` with `languageInfo` to **`/v1beta/`**, poll LRO to `done: true`, then `CreateEngine`/`:search` on `/v1/`. Use `NO_CONTENT` (without `chunkingConfig`) for structured-only JSONL.
14. **DO NOT use string `PROJECT_ID` inside `dataStoreSpecs[].dataStore`** or repeat the same DataStore twice.
    -> `dataStoreSpecs[].dataStore` strictly requires unique numeric `PROJECT_NUMBER` paths (`projects/123456789012/...`).
15. **DO NOT set `languageInfo.languageCode = "en"` on `ds-en` if non-English users need Mode 2 dense cross-lingual recall into English** (observed behavior, subject to change).
    -> Omit `languageInfo` on `ds-en` so it stays on the multilingual embedding slot, and key multi-store results by full `document.name` (not bare `doc_id`).

---

## Bundled Validator Scripts (`scripts/`, relative to skill root)

```bash
# 1. Audit a Discovery Engine v1 JSON Schema (root keys, keyPropertyMapping, quotas, c.<field> coupling)
python3 scripts/audit_schema.py path/to/schema.json --formula-fields c.popularity_score

# 2. Validate a RANK_BY_FORMULA expression (use -e or -- for leading '-' expressions, or '-' for stdin)
python3 scripts/validate_formula.py -e "1.0 * rr(-1.0 * default_rank, 2.0) + 0.05 * fill_nan(c.popularity_score, 0.0)" --pool-size 20

# 3. Validate ImportDocuments, UpdateDocument, or 5-step schema reset plans (see references/02-hybrid-ingestion.md)
python3 scripts/check_import_plan.py path/to/ingestion_plan.json

# 4. Validate REST wire payloads (auto-runs protobuf ParseDict when google-cloud-discoveryengine is installed)
python3 scripts/check_wire_payload.py --endpoint search path/to/payload.json
python3 scripts/check_wire_payload.py --endpoint create_datastore --api-version v1beta path/to/ds.json
python3 scripts/check_wire_payload.py --endpoint answer path/to/answer_payload.json --strict-proto
```
