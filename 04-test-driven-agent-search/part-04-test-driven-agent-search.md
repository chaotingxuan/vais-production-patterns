#### GOOGLE CLOUD AGENT SEARCH: PRODUCTION BEST PRACTICES · PART 4 OF 5

# Test-Driven Agent Search: Benchmarks, LLM Judges & Safe Rank Tuning

*Why tuning search schemas and ranking formulas by eyeballing ten queries breaks production relevance without warning, and how a test-driven evaluation suite separates genuine custom-ranking wins from noisy regressions.*

> **Series: Google Cloud Agent Search: Production Best Practices**
> - Part 1: Google Cloud Agent Search + AI Overviews: API Patterns Beyond the Quickstart
> - Part 2: Hybrid Ingestion in Agent Search: Batch vs. Streaming Without Race Conditions
> - Part 3: The Production Proxy Pattern for Agent Search: Pagination, Dual-Cache & FinOps
> - **Part 4 (This Post): Test-Driven Agent Search: Benchmarks, LLM Judges & Safe Rank Tuning**
> - Part 5: Architecting Multilingual Agent Search at 400M+ Scale
>
> *Disclaimer: Views and reference patterns here are my own and do not necessarily represent the views of Google. All examples and offline benchmark numbers are illustrative results from an anonymized evaluation setup using public Google Cloud Discovery Engine v1 APIs. Companion code is open-sourced in [`vais-production-patterns/04-test-driven-agent-search/`](https://github.com/chaotingxuan/vais-production-patterns/tree/main/04-test-driven-agent-search).*

---

## Stop Tuning Search by Eyeballing Ten Queries

When an engineering team migrates a large consumer marketplace onto **[Agent Search](https://docs.cloud.google.com/generative-ai-app-builder/docs)** on Gemini Enterprise Agent Platform (Google Cloud Agent Search), search tuning often starts the same way. Someone opens the preview console, types ten popular queries, notices one local tribute band ranking above a headline stadium tour, and immediately adds a custom `rankingExpression` or sets three schema fields to `"weight": "very_high"`.

That single query looks better. Across the other 99% of the query distribution, relevance drops without anyone noticing.

If you treat search configuration the way you treat application code — with a stratified evaluation benchmark, an automated judge, pre-flight schema and AST formula linting, and a CI regression gate — you catch those regressions before they reach production. In our own anonymized offline marketplace experiment, putting a CI gate in front of ranking changes prevented us from shipping a global linear formula that underperformed the out-of-the-box neural ranker (`0.7702` vs. `0.7743` NDCG@10) on text-dominant queries. That result clarified when `default_rank` should stay untouched and when custom `RANK_BY_FORMULA` genuinely earns its keep.

This post walks through the full **Test-Driven Agent Search** workflow: building a stratified benchmark from scratch, updating an LLM judge with hard business rules, enforcing verified [Discovery Engine `v1`](https://docs.cloud.google.com/generative-ai-app-builder/docs/reference/rest) schema and `RANK_BY_FORMULA` guardrails, and gating every tuning change on both NDCG@10 and MRR@10 in CI.

---

## 1. Solving the Evaluation Cold-Start: Stratified Reference and Synthetic Queries

You cannot optimize what you cannot measure, and human relevance labeling across thousands of query-document pairs rarely scales at sprint velocity. Instead, build a **200+ query stratified reference suite** split across six distinct production intent slices:

| Query Slice | Example Synthetic Query | Failure Mode It Catches |
| :--- | :--- | :--- |
| **Head** | `"aurora symphony"` | Popularity tie-breaking (major tour vs. local cover band) |
| **Compound** | `"solstice quartet civic arena"` | Multi-field lexical + entity alignment across title and venue |
| **Intent Modifier** | `"concerts in austin this weekend"` | Geo-scoping, temporal interpretation, and category recall |
| **Ambiguity** | `"cheap"` | Premature Stage 1 candidate starvation from aggressive thresholds |
| **Typos** | `"auorra symphny"` | Spell correction and query-expansion recall |
| **Support Intent** | `"how to download my mobile pass"` | Non-catalog FAQ routing and AI Overview grounding |

When real query logs are scarce or restricted by privacy rules, bootstrap the suite with **CoT-Self-Instruct** (reasoning through query intent before generating the query) and **Evol-Instruct** (iteratively mutating seed queries with typos, geographic qualifiers, and compound constraints), or generate schema-bound query batches directly via Vertex AI `generateSyntheticData` and BigQuery DataFrames.

### Avoid Scoring Against a Single-System Pool

One subtle benchmarking pitfall invalidates many early evaluations: **single-system pooling bias**. If you only grade the top 10 documents returned by your baseline system, any better document discovered by a candidate schema or formula starts unjudged (`grade = 0`), while the baseline enjoys an artificially inflated `IDCG@10`.

Take the deduplicated union of top-K candidates across every compared system before grading (`src/metrics.py` also deduplicates ranked IDs and unions explicit pool sets so `NDCG@K` stays strictly bounded to `[0.0, 1.0]`):

```python
def build_multi_system_pool(
    runs_by_system: Mapping[str, Sequence[str]],
    *,
    depth: int = 10,
) -> list[str]:
    seen: set[str] = set()
    pooled: list[str] = []
    for system_name in sorted(runs_by_system):
        for doc_id in runs_by_system[system_name][:depth]:
            if doc_id not in seen:
                seen.add(doc_id)
                pooled.append(doc_id)
    return pooled
```

---

## 2. Business-Rule LLM-as-a-Judge: Checking for Correlated-Prior Bias

Using Gemini Flash to grade retrieved candidates on a 0–2 scale (`0 = Irrelevant`, `1 = Partially Relevant`, `2 = Highly Relevant`) enables fast iteration. Across ~200 queries and ~1,700 unique candidates, a full grading pass finishes in minutes.

The first version of our judge (**V1**) graded purely on generic text relevance and produced a `0.7678` baseline NDCG@10 on our anonymized test suite. That raised an important question: was the search engine genuinely strong, or were we seeing **correlated-prior bias**, where the search foundation model and Gemini Flash agree simply because they share similar semantic priors?

To test that hypothesis, we updated the rubric (**V2**) to enforce three strict marketplace visibility rules directly in the judge prompt and deterministic post-grader (`src/judge.py`):

1. **Geographic Proximity:** For local-intent queries, downgrade any event more than `100` miles from the visitor's origin coordinates by 1 grade (`2 -> 1`, `1 -> 0`; max grade `1`).
2. **Popularity Tie-Breakers:** Headline tours (`popularity_score >= 0.65`) must outrank local tribute nights or minor plays with overlapping names.
3. **Temporal Freshness:** Mark expired events (`< 0` days) as `0`, while removing artificial decay penalties on far-future events (matching long-horizon stadium tours booked up to 5,000 days out).

When we re-scored the exact same baseline results under the stricter V2 business-rule rubric, baseline NDCG@10 did not fall. **It increased from `0.7678` to `0.7743`.** That confirmed the base Agent Search neural ranker already captured geographic context and entity prominence without custom overrides.

For pairwise comparisons (System A vs. System B), run **symmetric response-flipping** (`debiased_pairwise_judge` in `src/judge.py`) so an LLM judge's positional bias toward the first option collapses cleanly into a `TIE` rather than a phantom win.

---

## 3. The 4-Stage Automated Optimization Loop and CI Gate

In practice, teams can structure search tuning into four incremental stages, starting with the lowest-blast-radius changes and escalating to custom ranking only when measurable gaps remain:

![Figure 1: Test-Driven Agent Search Evaluation and Optimization Loop](../diagrams/part4_test_driven_optimization_loop.png)
*Figure 1: Each tuning stage, from synonym discovery to custom formulas, must pass pre-flight Schema/Formula guards and the global plus per-slice NDCG@10 and MRR@10 CI quality gate.*

1. **`query_optimizer` (Synonyms and Query Expansion):** Fix vocabulary mismatches (slang, regional nicknames, abbreviations) via synonym Controls and `queryExpansionSpec` before touching weights.
2. **`heuristic_optimizer` (Thresholds and Request Knobs):** Tune `spellCorrectionSpec`, `relevanceThreshold`, and metadata filters to reduce zero-result queries without flooding recall with noise.
3. **`rank_optimizer` (Schema Audit and Cross-Validated Formulas):** Run pre-flight schema linting (`src/schema_auditor.py`) and cross-validated `RANK_BY_FORMULA` sweeps (`src/formula_guard.py`) when proprietary business signals justify custom scoring.
4. **`surgical_patcher` (Targeted ~1% Edge-Case Rules):** Apply narrow `boostSpec` or serving Controls for high-visibility merchandising or disambiguation edge cases instead of distorting global ranking.

*(Repo scope note: The companion module `04-test-driven-agent-search/` ships the reusable evaluation core — stratified fixtures in `data/synthetic_golden_queries.json`, pooling and metrics, V2 business-rule judge, Discovery Engine `v1` schema auditor, recursive-descent `RANK_BY_FORMULA` guard, and the NDCG@10 + MRR@10 CI gate — so you can plug any offline sweep or LLM-assisted optimizer into the same deterministic pass/fail gate. On a 200-query suite, tiny deltas like `-0.002` can fall within sampling noise; pair hard CI guardrails with paired bootstrap significance checks before shipping marginal changes.)*

Before running automated sweeps, lock down two layers of Discovery Engine `v1` rules that routinely trip teams up: **JSON Schema constraints** and **`RANK_BY_FORMULA` mechanics**.

---

## 4. Verified Schema Rules: Field Weights, Quotas, and Part 3 Coupling

### Rule 1: `weight` Annotations Are Stage 1 Lexical Only (and Illegal on `keyPropertyMapping`)

In public Discovery Engine `v1`, field weights live strictly on the JSON Schema `"weight"` annotation (`very_low`, `low`, `default`, `high`, `very_high`). Three verified behaviors prevent wasted hours debugging `HTTP 400` errors and unexpected ranking drops:

- **Do not put `"weight"`, `"searchable"`, or explicit `"indexable"` on `keyPropertyMapping` fields:** Validation allows `"weight"` only on `searchable=true` string fields and rejects `"weight"`, `"searchable"`, and any explicit `"indexable"` key (even `"indexable": false`) on `keyPropertyMapping` fields (`title`, `description`, `category`, including inside primitive array `items`) with `INVALID_ARGUMENT`. Mapping a field to `"keyPropertyMapping": "title"` gives it dedicated title-region weighting automatically.
- **Weights affect Stage 1 lexical scoring only:** Dense embeddings and Stage 2 neural reranking concatenate searchable fields without reading `"weight"`.
- **Single-concept pooling on verbose `high` and `very_high` fields:** Single-concept pooling applies to **both `"weight": "high"` and `"weight": "very_high"`**, not just `"very_high"`. Reserve `"very_high"` for at most one short exact identifier (such as a SKU code or short display ID), and keep verbose prose or AI-generated summaries (`ai_summary`, `description`, `body`) at `"default"` (or lower) so incidental prose words do not saturate concept scoring and overpower exact title matches before Stage 2 reranking runs.

### Rule 2: How Discovery Engine `v1` Schema Quotas Are Counted

Exceeding schema quotas returns `HTTP 400 INVALID_ARGUMENT` (and omitting `"$schema"` or `"type": "object"` at the root also fails validation). Knowing each cap enforced by `src/schema_auditor.py` prevents painful schema rewrites:

| Schema Construct | Counts Toward 50-Field Quotas? | Notes |
| :--- | :---: | :--- |
| Primitive leaf with `indexable` / `searchable` / `retrievable` | **Yes (1 per leaf)** | Separate caps: **50 indexable**, **50 searchable**, **50 retrievable**, **10 `prefixMatchable`**, **10 `partialMatchable`**, **3 `saytCompatible`**, **1,000 total nodes**. |
| Parent `object` node (`a.b`) | **No** | Counts toward the 1,000 total-fields cap only; `OBJECT` nodes cannot set `indexable`, `searchable`, `retrievable`, or `weight`. |
| Array of primitives (`tags[]`) | **Yes (1)** | Put annotations on `items`, not on the outer `type: "array"` node *(except `"keyPropertyMapping": "embedding_vector"` on numeric embedding arrays)*. |
| Array of structs (`reviews[].author`, `reviews[].rating`) | **Yes (1 per leaf)** | Each annotated leaf path inside `items.properties` counts individually. |
| Schema `derived_properties` | **Yes** | Unlike `Document.derivedStructData`, schema `derived_properties` DO consume the 50-field and 1,000-node quotas. |
| `keyPropertyMapping` fields (`title`, `description`, `uri`, `category`) | **No** *(indexable/searchable)* | Cannot be marked `indexable` or `searchable`; do not consume the 50-field indexable budget. |
| `Document.id` & `Document.derivedStructData` | **No** | System-managed outside schema field configs. |

### Rule 3: Part 3 and Part 4 Schema Coupling (`retrievable=true`)

In Part 3, we offloaded bulky display fields via `retrievable: false` (while keeping compact grounding fields `retrievable: true` if serving managed AI Overviews). **Watch the Part 4 coupling:** any top-level numeric field you reference as `c.<field>` inside a `RANK_BY_FORMULA` expression **must remain `retrievable: true`**. Our `audit_schema()` checker (`src/schema_auditor.py`) catches violations automatically in CI:

```python
report = audit_schema(
    candidate_schema,
    formula_custom_fields=["c.popularity_score"],
)
assert report.ok, report.errors
```

---

## 5. Benchmarking `default_rank` vs. Custom `RANK_BY_FORMULA` (and 6 Formula Pitfalls)

Using 25 stratified cross-validation folds (5 seeds × 5 folds) with Reciprocal Rank (`rr`) normalization across `default_rank`, `semantic_similarity_score`, `keyword_similarity_score`, `topicality_rank`, `boosting_factor`, and `c.popularity_score`, we tested whether a single global linear formula beat the out-of-the-box ranker on our illustrative V2 offline benchmark:

| Ranking Configuration / Learned Term | Illustrative V2 NDCG@10 / Learned Weight | Engineering Takeaway |
| :--- | :---: | :--- |
| **OOTB Baseline (`default_rank`)** | **0.7743** | Strong baseline on text-dominant queries; captures non-linear relevance automatically. |
| **Global Linear Custom Formula** | 0.7702 (`-0.0041`) | **Blocked by CI gate.** A single global linear blend added noise without live geo or conversion telemetry. |
| `rr(-1.0 * default_rank, 2.0)` | `1.0000` | On text-centric queries, the solver placed nearly all weight back onto OOTB ranking. |
| `rr(semantic_similarity_score, 2.0)` | `0.0622` | Marginal secondary lift already largely priced into `default_rank`. |
| `rr(keyword_similarity_score, 2.0)` | `0.0391` | Small lexical nudge. |
| `c.popularity_score` | `0.0000` | Redundant globally on this specific query slice without live conversion or geo features. |

### Why That Experiment Does Not Mean "Never Use Custom Ranking"

Avoid over-generalizing one offline benchmark. Our global linear override lost to `default_rank` for three specific reasons: (1) we applied one uniform linear equation across every query slice, (2) our offline suite lacked live visitor geolocation and proprietary conversion or margin telemetry, and (3) an LLM judge naturally correlates closely with the base Agent Search neural ranker.

In production, **custom ranking (`RANK_BY_FORMULA` and `boostSpec`) regularly beats `default_rank`** whenever ranking depends on proprietary business signals the search model cannot infer from document text alone:

| Scenario | Recommended Strategy | Why |
| :--- | :--- | :--- |
| **General text / semantic discovery without proprietary KPIs** | **Start with `default_rank`** | Low maintenance overhead and automatic inheritance of continuous neural ranker updates. |
| **Proprietary commercial signals** (gross margin, live conversion rate, inventory urgency, verified-seller tier, SLA priority) | **Custom `RANK_BY_FORMULA` (validated on live clicks and conversions)** | OOTB ranking cannot see private business economics; blending `rr(-1.0 * default_rank, k)` with `c.margin_score` or `c.conversion_rate` can drive measurable commercial lift. |
| **Strict freshness or geographic decay** (breaking news, local delivery, expiring listings) | **Intent-scoped `RANK_BY_FORMULA` or `boostSpec`** | Apply custom formulas selectively on freshness- or geo-sensitive slices rather than overriding exact known-item lookups. |
| **Narrow ~1% domain edge cases** (merchandising pins, known entity disambiguation) | **Targeted `boostSpec` / `surgical_patcher` rules** | Solves high-visibility edge cases without disturbing the other 99% of the query distribution. |

**The core rule:** Treat `default_rank` as your CI baseline, and ship custom formulas whenever your evaluation suite and online A/B metrics demonstrate a clear win.

When you *do* deploy a `RANK_BY_FORMULA` expression, validate it with a real AST parser (`src/formula_guard.py`) rather than brittle regexes, and watch for six runtime pitfalls:

1. **Set `rankingExpressionBackend="RANK_BY_FORMULA"` explicitly:** If you omit `rankingExpressionBackend`, Agent Search defaults to `RANK_BY_EMBEDDING` and rejects the request unless `embeddingSpec` is supplied.
2. **Negate all 1-based ascending rank signals:** Not just `default_rank` (and its alias `base_rank`), but also **`topicality_rank`, `pctr_rank`, and `freshness_rank`** are 1-based ascending ranks (`1` = top rank; smaller `document_age` = fresher). Writing `+ default_rank` or `+ topicality_rank` **inverts** your result list; negate them (`-1.0 * default_rank` or `rr(-1.0 * default_rank, 2.0)`).
3. **Stick to the exact operator grammar:** `RANK_BY_FORMULA` supports only `+`, `*`, parentheses, negative numeric literals (`-1.0`, writing subtraction as `+ -1.0 * expr`), `log(x)`, `exp(x)`, `rr(expr, k)` (`k > 0`), `fill_nan(a, b)`, and `is_nan(x)`. Division `/`, binary `-`, unary `-signal`, unary `+2.0`, `**`, and misspelled built-in names return HTTP 400.
4. **Watch the inverted `is_nan(x)` docstring:** Older proto comments claim `is_nan(x)` returns `0` when NaN and `1` otherwise. In observed serving execution *(subject to change across releases; verify against your live engine)*, **`is_nan(x)` returns `1.0` when NaN and `0.0` otherwise**.
5. **Respect custom signal syntax and silent sparse fallback (`c.<field>`):** Custom signals must match `^c\.[a-zA-Z][a-zA-Z0-9_]*$` and read only top-level numeric retrievable fields (`c.a.b` and `c.123` fail lexing). If a field is missing on *some* candidates without `fill_nan`, NaN propagates; if **zero** candidates contain a value for `c.<field>`, evaluation fails before `fill_nan` runs and **returns HTTP 200 while falling back to OOTB ranking**.
6. **Small candidate pools (`< 50` docs) distort `rr(expr, k)`:** For `N=10` and `k=60`, `rr()` compresses into a tiny `0.0021` span (`1/61 - 1/70`), muting rank terms relative to unranked numbers, and ties inside `rr()` break in **reversed** input order. Keep `k` small (e.g., `k=2.0`) when normalizing small pools.

### Inspecting `SearchResult.rankSignals` Without Guessing

You do **not** need to pass `relevanceScoreSpec.returnRelevanceScore` to inspect ranking signals (`returnRelevanceScore` populates bucketized `modelScores["relevance_score"]`, not `rankSignals`). On default structured, unstructured, chunking, and blended configs (not Basic Website Search), **`SearchResult.rankSignals` is populated automatically** on each response:
- **Present by default:** `defaultRank`, `boostingFactor` (`log2(boost) / 10.0`).
- **Conditional:** `keywordSimilarityScore` (a managed lexical scorer, *not* pure BM25 despite legacy naming), `relevanceScore` (neural cross-attention score when Semantic add-on is active), `semanticSimilarityScore` (embedding score; omitted on quoted queries), `topicalityRank`, `pctrRank`, `documentAge`, `precomputedExpressionValues`, and `customSignals` (`c.<field>` for top-level numeric `retrievable=true` fields).
- **Formula-only:** `freshness_rank` works inside formulas but is not returned in `rankSignals` (inspect `documentAge` instead).

---

## 4 Takeaways for Search Engineering Teams

1. **Build a 6-slice stratified benchmark before touching weights or formulas:** Pair CoT/Evol-Instruct synthetic query expansion with multi-system candidate pooling and duplicate-resilient metrics so every tuning experiment is judged on an unbiased `IDCG@10`.
2. **Encode real business rules into your LLM judge (V2) and gate both NDCG@10 and MRR@10:** Generic text relevance can mask correlated-prior bias. Explicit geographic, popularity, and freshness rules — plus symmetric response-flipping and global/per-slice NDCG@10 + MRR@10 CI gates — turn automated judging into a dependable release gate.
3. **Lint schemas automatically before `schemas.patch`:** Block `"weight"`, `"searchable"`, and explicit `"indexable"` on `keyPropertyMapping` fields, keep verbose prose out of both `high` and `very_high`, audit all quotas (including `derived_properties`), and verify `c.<field>` signals remain `retrievable=true`.
4. **Make every custom formula earn its keep in CI:** Start from `default_rank` as your baseline, deploy `RANK_BY_FORMULA` where proprietary business signals deliver verified lift, and parse every expression with a real AST validator to catch sign inversion across all 1-based rank signals, invalid operators, `is_nan()` polarity, and silent sparse-field fallback.

---

## Next Steps

- **Run the companion code:** Explore the metric utilities, V2 business-rule judge templates, schema auditor, AST-based `RANK_BY_FORMULA` guard, NDCG@10 + MRR@10 CI quality gate, synthetic query fixtures (`data/synthetic_golden_queries.json`), and `pytest` suite in [`vais-production-patterns/04-test-driven-agent-search/`](https://github.com/chaotingxuan/vais-production-patterns/tree/main/04-test-driven-agent-search).
- **Test-drive your ranking formulas with our Agent Skill:** Bring Part 4's rigorous test-driven ranking approach directly into your IDE by installing the companion skill (`npx skills add chaotingxuan/vais-production-patterns -a antigravity`). Your AI coding assistant can instantly use `validate_formula.py` and the schema auditor to catch sign inversions, invalid embedding dimensions, and forbidden outer-array keys.
- **Review the official docs:** Check the [Agent Search documentation](https://docs.cloud.google.com/generative-ai-app-builder/docs) and the [Discovery Engine REST API reference](https://docs.cloud.google.com/generative-ai-app-builder/docs/reference/rest).
- **Continue the series:** Read **Part 5: Architecting Multilingual Agent Search at 400M+ Scale** to scale language-partitioned indexes and cross-lingual retrieval.
