# Reference 04: Schema Auditing, `RANK_BY_FORMULA` & Evaluation Gates

Load this reference when authoring/patching Discovery Engine `v1` JSON Schemas, writing `RANK_BY_FORMULA` expressions, inspecting `SearchResult.rankSignals`, or building NDCG@10 / MRR@10 evaluation gates.

**Always run both bundled scripts before finalizing:**
- `python3 scripts/audit_schema.py <schema.json> [--formula-fields c.<field> ...]`
- `python3 scripts/validate_formula.py "<rankingExpression>" [--pool-size N]`

## 1. Verified Discovery Engine `v1` JSON Schema Rules & Quotas
- **Root keywords required:** `"$schema": "https://json-schema.org/draft/2020-12/schema"` and `"type": "object"`.
- **`keyPropertyMapping` restrictions:** Fields mapped to `keyPropertyMapping` (`title`, `description`, `uri`, `category`, including inside primitive array `items`) **must NOT set `weight`, `searchable`, or any explicit `indexable` key (even `indexable: false`)** — all fail with `INVALID_ARGUMENT`.
- **`object` & `array` parent restrictions:**
  - `type: "object"` nodes cannot set `indexable`, `searchable`, `retrievable`, or `weight`.
  - Outer `type: "array"` nodes cannot set `indexable`, `searchable`, `retrievable`, `weight`, `dynamicFacetable`, `exactSearchable`, `nested`, `recommendationsFilterable`, or non-embedding `keyPropertyMapping`. **Verified exception:** `"keyPropertyMapping": "embedding_vector"` **paired with a positive integer `"dimension"`** (and `items.type == "number"`). Put all other annotations on `items`.
- **`weight` annotations (`very_low`, `low`, `default`, `high`, `very_high`):**
  - Allowed only on `searchable: true` string fields; affects **Stage 1 lexical scoring only**.
  - **Single-concept pooling applies to BOTH `"high"` AND `"very_high"`.** Keep verbose prose (`description`, `ai_summary`, `body`, `transcript`) at `"default"` or lower; reserve `"very_high"` for at most one short exact identifier (SKU/code).
- **Separate Schema Quotas (including `derived_properties`!):**
  - `50` `indexable` leaves
  - `50` `searchable` leaves
  - `50` `retrievable` leaves
  - `10` `prefixMatchable` leaves (separate cap)
  - `10` `partialMatchable` leaves (separate cap)
  - `3` `saytCompatible` leaves
  - `1,000` total schema nodes (`object` parents count here only; `Document.id` and `Document.derivedStructData` do not count)
- **Custom Ranking Coupling:** Every `c.<field>` in `RANK_BY_FORMULA` must match `^[a-zA-Z][a-zA-Z0-9_]*$`, be a top-level `number`/`integer` property, and remain `"retrievable": true`.

## 2. `RANK_BY_FORMULA` Exact Grammar & 6 Runtime Pitfalls
1. **Explicit backend:** Always set `"rankingExpressionBackend": "RANK_BY_FORMULA"` (omitting defaults to `RANK_BY_EMBEDDING`, which requires non-empty `embeddingSpec.embeddingVectors`).
2. **Negate ALL 1-based ascending rank signals (and never pass negatives to `log()`):** `default_rank` (alias `base_rank`), `topicality_rank`, `pctr_rank`, `freshness_rank`, `media_prefix_similarity_rank`, and `media_semantic_similarity_rank` all have `1 = best` (and smaller `document_age` = fresher). Positive `+ default_rank`, `+ topicality_rank`, or `-1.0 * rr(-1.0 * default_rank, 2.0)` inverts ordering! Negate as `-1.0 * default_rank`, `rr(-1.0 * default_rank, 2.0)`, or `-1.0 * log(default_rank)` (never `log(-1.0 * default_rank)`, which produces `NaN`).
3. **Strict operator grammar:** Allowed ONLY: `+`, `*`, parentheses, negative numeric literals (`-1.0`; write subtraction as `+ -1.0 * expr`), `log(x)`, `exp(x)`, `rr(expr, k)` (`k` must be a bare unparenthesized finite positive literal — `(2.0)` fails!), `fill_nan(a, b)`, `is_nan(x)`. Rejected (`HTTP 400`): `/`, binary `-`, unary `-signal`, unary `+2.0`, `**`, misspelled built-in signals. Built-in names normalize camelCase/PascalCase to canonical snake_case (`bm25Score`, `RelevanceScore`, plus the 7 public `media_*` signals).
4. **Inverted `is_nan(x)` docstring (observed behavior, subject to change):** Older proto comments claim `0` for NaN; observed runtime returns **`1.0` when NaN and `0.0` otherwise**. Always verify on your live engine.
5. **Custom signal syntax & silent sparse fallback:** `c.<field>` matches `^c\.[a-zA-Z][a-zA-Z0-9_]*$` (top-level numeric retrievable only). If **zero** candidates have `c.<field>`, evaluation fails before `fill_nan` and **returns HTTP 200 falling back silently to OOTB ranking**.
6. **Small candidate pool `rr()` distortion:** For `N < 50`, `k = 60` compresses dynamic range into a tiny span and breaks ties in reversed input order; use smaller `k` (e.g. `2.0`).

## 3. `SearchResult.rankSignals` & Eval Gate Design
- `SearchResult.rankSignals` populates automatically on default structured/unstructured/chunking/blended configs (NOT Basic Website Search) without setting `relevanceScoreSpec.returnRelevanceScore` (which controls `modelScores["relevance_score"]`).
- Fields: `defaultRank` (float), `boostingFactor` (`log2(boost)/10.0`), `keywordSimilarityScore`, `relevanceScore`, `semanticSimilarityScore`, `topicalityRank`, `pctrRank`, `documentAge`, `precomputedExpressionValues` (`list[float]`, NOT dict), `customSignals`. `freshness_rank` is formula-only.
- **Evaluation Best Practices:** Build a 6-slice stratified benchmark (head, compound, intent modifier, ambiguity, typo, support); always use **multi-system candidate pooling** + duplicate-deduplicated NDCG@K (`<= 1.0`); encode hard domain business rules + symmetric response-flipping in LLM judges; gate CI on **both global and per-slice NDCG@10 and MRR@10** against `default_rank` baseline (use custom formulas where proprietary business signals beat `default_rank`).
