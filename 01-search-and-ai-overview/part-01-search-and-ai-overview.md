#### GOOGLE CLOUD AGENT SEARCH: PRODUCTION BEST PRACTICES · PART 1 OF 5

# Google Cloud Agent Search + AI Overviews: API Patterns Beyond the Quickstart

*Default quickstart code leaves major relevance, latency, and cost gains on the table. Here are the verified Discovery Engine `v1` patterns that help make Agent Search and AI Overviews fast, predictable, and cost-controlled in production.*

> **Series: Google Cloud Agent Search: Production Best Practices**
> - **Part 1 (This Post): Google Cloud Agent Search + AI Overviews: API Patterns Beyond the Quickstart**
> - Part 2: Hybrid Ingestion in Agent Search: Batch vs. Streaming Without Race Conditions
> - Part 3: The Production Proxy Pattern for Agent Search: Pagination, Dual-Cache & FinOps
> - Part 4: Test-Driven Agent Search: Benchmarks, LLM Judges & Safe Rank Tuning
> - Part 5: Architecting Multilingual Agent Search at 400M+ Scale
>
> *Disclaimer: Views and reference patterns here are my own and do not necessarily represent the views of Google. All examples use anonymized reference architectures and public Google Cloud Discovery Engine v1 APIs. Companion code is open-sourced in [`vais-production-patterns/01-search-and-ai-overview/`](https://github.com/chaotingxuan/vais-production-patterns/tree/main/01-search-and-ai-overview).*

---

## Why Quickstart AI Overviews Feel Slow, Brittle, and Expensive

Most teams start building with **[Agent Search](https://docs.cloud.google.com/generative-ai-app-builder/docs)** on Gemini Enterprise Agent Platform (Google Cloud Agent Search) by copying the quickstart `:search` call from the [Discovery Engine REST API reference](https://docs.cloud.google.com/generative-ai-app-builder/docs/reference/rest) and turning `summarySpec` on. Within a week of putting real visitors in front of an enterprise media or document catalog, four production issues commonly appear:

1. **Search latency spikes from ~200 ms to 2–4 seconds:** Waiting synchronously for an inline LLM summary blocks the entire search results page.
2. **Answers flip languages unexpectedly:** Even when you set `SearchRequest.languageCode = "es-ES"`, English or mixed-language summaries can still slip through.
3. **Blank AI boxes confuse readers:** When safety filters, low grounding scores, or timeouts skip generation, the UI shows an empty card with no clean fallback.
4. **Add-on costs climb faster than expected:** Passing a `session` parameter or calling `:answer` naively can trigger duplicate search billing or unintended generative add-on charges.

You can resolve each of these issues using public Discovery Engine `v1` API parameters once you understand the exact wire contract.

---

## 1. Choosing the Right Endpoint (and Eliminating Duplicate Search Billing)

Discovery Engine `v1` exposes three ways to generate AI Overviews:

| Endpoint (`v1` REST) | Execution Model | Custom Preamble Field | Recommended Production Fit |
| :--- | :--- | :--- | :--- |
| `SearchService` `:search` (`contentSearchSpec.summarySpec`) | Single synchronous RPC (results wait for LLM) | `summarySpec.modelPromptSpec.preamble` | Simple prototypes or backend batch Q&A where 2–4 s total latency is acceptable. |
| `ConversationalSearchService` `:answer` (`AnswerQuery`) | Decoupled second call after `:search` | `answerGenerationSpec.promptSpec.preamble` | **Production web and mobile apps:** render search links in ~200 ms, then load the AI Overview asynchronously with top-level `groundingSpec` and multi-turn history (`maxRephraseSteps` up to 5). |
| `ConversationalSearchService` `:streamAnswer` (`StreamAnswerQuery`) | Server-streaming JSON array (`[{...}, {...}]`) after `:search` | `answerGenerationSpec.promptSpec.preamble` | **Lowest perceived latency:** stream tokens progressively into the AI Overview card immediately after Step 1 search finishes (note: `:streamAnswer` enforces `maxRephraseSteps <= 1`). |

![Figure 1: Two-Step Zero-Double-Billing Search and AI Overview Flow](../diagrams/part1_two_step_search_answer.png)
*Figure 1: Decoupled two-step `:search` to `:answer` / `:streamAnswer` flow reusing persisted search results via `session` and `queryId` without duplicate Search billing.*

### Three Wire-Schema Details Most Teams Miss on `:answer`
1. **Reuse Step 1 search results properly:** `AnswerQueryRequest` has no `searchAddonSpec`. Calling `:answer` with only `query.text` executes a brand-new search and bills you twice for Search requests. Instead, pass `session` (`.../sessions/-`) plus `sessionSpec.searchResultPersistenceCount` on Step 1 `:search`, then pass `session`, `query.queryId`, and the **matching `query.text`** on Step 2 `:answer` or `:streamAnswer`. If you instead pass `searchSpec.searchResultList`, do not send bare `{"document": "..."}` resource names. Discovery Engine `v1` requires `unstructuredDocumentInfo` (including inline `extractiveSegments` or `documentContexts`) or `chunkInfo`, and does not re-fetch documents by name alone.
2. **Put `groundingSpec` at the top level with exact enum strings:** On `AnswerQueryRequest`, `groundingSpec` is a **top-level field** (sibling to `answerGenerationSpec`, *not* nested inside it), and `filteringLevel` requires `"FILTERING_LEVEL_LOW"` or `"FILTERING_LEVEL_HIGH"` (passing `"LOW"` or `"HIGH"` returns `HTTP 400`).
3. **Stay inside Core LLM on ENTERPRISE tier:** On an `ENTERPRISE` Engine, keeping `queryRephraserSpec.maxRephraseSteps <= 1` and `relatedQuestionsSpec.enable = false` avoids advanced LLM add-on charges.

### Writing Custom Preambles That Follow Citations

When customizing tone or format (for example, bulleted executive summaries), match the instruction style Gemini answer models expect (`src/specs.py`):

```python
DEFAULT_GEMINI_CITATION_PREAMBLE = (
    "Given a user query and a list of sources, write a concise response that cites "
    "individual sources as comprehensively as possible. Each source is independent and "
    "might repeat or contradict content from other sources. Format key takeaways as short "
    "bullet points when comparing multiple facts."
)
```

---

## 2. Answer Language Precedence: Why `SearchRequest.languageCode` Won't Fix Your Summary

One of the most common surprises in Discovery Engine `v1` is that **top-level `SearchRequest.languageCode` is not passed into summary or answer language resolution**. It sets only search retrieval locale.

Here is the actual precedence order across endpoints:

- **On `:search` (`summarySpec`):**
  - **Single-DataStore standard path:** `summarySpec.languageCode`, then `DataStore.languageInfo`, then auto-detected query language, then `"en"`.
  - **Structured, multi-DataStore blended, or chunked path:** `summarySpec.languageCode`, then auto-detected query language (unbiased; unknown defaults to `"en"`, so auto-detection usually wins before DataStore language), then `DataStore.languageInfo`, then `"en"`.
- **On `:answer` and `:streamAnswer`:**
  - `AnswerQueryRequest` has no `summarySpec` and no top-level `languageCode`. Precedence is **`answerGenerationSpec.answerLanguageCode`**, then auto-detected query language, then `DataStore.languageInfo` (**empty on Engine-level calls**), then `"en"`.

**Production rule:** Whenever deterministic output language matters, set `summarySpec.languageCode` on `:search` and `answerGenerationSpec.answerLanguageCode` on `:answer` or `:streamAnswer` explicitly — especially on Engine-level `:answer` calls, where there is no DataStore-level language fallback.

---

## 3. Handling Skipped Reasons and UTF-8 Byte Citations Cleanly

Two subtle response-parsing details can break real frontends even when mocked tests pass:
1. **`Answer.State` has no `"SKIPPED"` enum:** When an answer is skipped on `:answer` or `:streamAnswer`, Discovery Engine returns `state: "SUCCEEDED"` with an empty `answerText` and a **non-empty `answerSkippedReasons` array**. Check `answerSkippedReasons` directly rather than checking for a non-existent `"SKIPPED"` state.
2. **Citation indices are UTF-8 byte offsets serialized as JSON strings:** Both `citations[].startIndex`/`endIndex` and `groundingSupports[].startIndex`/`endIndex` are `int64` UTF-8 byte offsets (omitted when `0`, serialized as strings in canonical REST JSON). Slice on `text.encode("utf-8")` (`slice_utf8_bytes` in `src/fallbacks.py`) so accents, emojis, or CJK characters do not shift inline citation badges, and handle both `chunkInfo` and `unstructuredDocumentInfo` references.

Public Discovery Engine `v1` defines **11 `SummarySkippedReason`** values on `:search` and **12 `AnswerSkippedReason`** values on `:answer`/`:streamAnswer`. Map them deterministically (`src/fallbacks.py`):

| Public `v1` Enum Value | Endpoint | Public `v1` Meaning | Recommended UI / Ops Action |
| :--- | :---: | :--- | :--- |
| `ADVERSARIAL_QUERY_IGNORED` / `JAIL_BREAKING_QUERY_IGNORED` | Both | Query flagged as adversarial or jailbreaking when ignore flags are enabled. | Hide AI card silently (`INFO`). |
| `NON_SUMMARY_SEEKING_QUERY_IGNORED` / `NON_ANSWER_SEEKING_QUERY_IGNORED` *(and `_V2`)* | Both | Query classified as chitchat, navigational, or unclear intent. | Hide AI card silently (`INFO`). |
| `OUT_OF_DOMAIN_QUERY_IGNORED` / `NO_RELEVANT_CONTENT` | Both | Retrieved documents or chunks failed relevance filtering, or zero docs matched. | Show subtle notice: *"Showing direct search results."* |
| `POTENTIAL_POLICY_VIOLATION` | Both | Safety filter blocked generation (`safetySpec.enable=true` on `:answer`). | Hide AI card silently (`WARNING`). |
| `CUSTOMER_POLICY_VIOLATION` | Both | Triggered a configured policy exclusion. | Hide AI card silently (`INFO`). |
| `LOW_GROUNDED_ANSWER` | `:answer` only | Top-level `groundingSpec.filteringLevel` (`FILTERING_LEVEL_LOW` or `FILTERING_LEVEL_HIGH`) rejected the answer due to low grounding confidence. | Show notice that sources did not meet grounding confidence (`INFO`). |
| `USER_DEFINED_CLASSIFICATION_QUERY_IGNORED` / `UNHELPFUL_ANSWER` | `:answer` only | Filtered by custom classification or helpfulness quality check. | Hide AI card silently (`INFO`). |
| `TIME_OUT` | `:search` only | Generative summary exceeded the RPC deadline budget. | Keep instant search results visible; optionally retry `:answer` async (`WARNING`). |
| `LLM_ADDON_NOT_ENABLED` | `:search` only | Summary or session requested without `disableGenerativeAnswerAddOn=true` on an Engine missing `SEARCH_ADD_ON_LLM`. | **Alert on-call ops** (`ERROR`) for configuration mismatch. |

---

## 4. Verified Recall, Expansion, and Extractive Content Knobs

### Debunking `pinUnexpandedResults`
You will occasionally see posts claiming that setting `pinUnexpandedResults: false` prevents penalizing synonym Controls. That explanation is inaccurate on three counts:
1. `pinUnexpandedResults` is already `false` by default in proto3.
2. It applies **only** to automatic low-recall query expansion fallback (`queryExpansionSpec.condition = "AUTO"`), not to synonym Controls.
3. When `orderBy` is empty (standard relevance sorting), Agent Search pins unexpanded exact hits at the top regardless of `pinUnexpandedResults` (`false` only suppresses `pinnedResultCount` in the response). Setting `pinUnexpandedResults: false` changes ordering **only when `orderBy` is non-empty**, allowing expanded and unexpanded matches to interleave strictly by your sort field (such as `publish_date desc`). *(Note: `queryExpansionSpec` is a single-DataStore feature and is rejected on multi-DataStore blended searches.)*

### Tuning Stage 1 Cutoffs: `relevanceThreshold` and `relevanceFilterSpec`
`relevanceThreshold` runs during **Stage 1 lightweight scoring before Stage 2 neural reranking**. Anything cut here does not reach the neural reranker:
- **`LOWEST`**: Disables Stage 1 score filtering completely (useful for recall debugging).
- **`LOW`** (recommended baseline): Preserves recall on ambiguous queries like `"cheap"` while filtering clear noise.
- **`MEDIUM` / `HIGH`**: Increasingly strict cutoffs that can starve ambiguous queries before Stage 2 sees them.
- For independent keyword vs. semantic control, use **`SearchRequest.relevanceFilterSpec`**, wrapping each side in a **`RelevanceThresholdSpec` message** (`{"relevanceThreshold": "LOW"}` or `{"semanticRelevanceThreshold": 0.25}` — not bare floats, which fail with `HTTP 400`, and custom float thresholds apply only on supported corpora).

### Extractive Segments vs. Snippets (and Automatic `rankSignals`)
For `CONTENT_REQUIRED` or chat-enabled DataStores, request `extractiveContentSpec.maxExtractiveSegmentCount: 2` (with `returnExtractiveSegmentScore: true`; keep `maxExtractiveAnswerCount: 0` on chunked DataStores) rather than short highlighted `snippets`. Extractive segments preserve complete verbatim paragraphs and page numbers. Meanwhile, `SearchResult.rankSignals` populates automatically on default structured, unstructured, chunking, and blended configs (not Basic Website Search), giving you `defaultRank` (float), `semanticSimilarityScore`, and `keywordSimilarityScore` out of the box.

---

## 5. Per-Request FinOps (`searchAddonSpec`) and Built-In Answers vs. ADK + Gemini

Under Google Cloud Agent Search **[Configurable Pricing](https://cloud.google.com/generative-ai-app-builder/pricing)** (for single-DataStore engines; note `searchAddonSpec` is rejected on multi-DataStore blended searches), dynamic per-request add-on routing uses **`SearchRequest.searchAddonSpec`** rather than `v1beta` `PersonalizationSpec` (which does not stop KPI/Personalization billing):

```python
payload["searchAddonSpec"] = {
    "disableSemanticAddOn": False if opts.include_inline_summary else opts.disable_semantic_add_on,
    "disableKpiPersonalizationAddOn": opts.disable_kpi_personalization_add_on,
    "disableGenerativeAnswerAddOn": not opts.include_inline_summary,
}
```

Watch the two verified billing rules encoded above:
1. **Inline generative summaries force Semantic billing:** Requesting an inline summary bills the Semantic add-on even if `disableSemanticAddOn=true`.
2. **`session` alone triggers Generative Answer billing on `:search`:** In our two-step architecture, Step 1 passes `session: ".../sessions/-"` to persist results for Step 2 `:answer`. On Configurable Pricing single-DataStore engines, set `disableGenerativeAnswerAddOn: true` on Step 1 `:search` so Step 1 does not trigger generative billing.

### When to Use Built-In `:answer` vs. Agent Development Kit (ADK) + Gemini Flash-Lite

When your application needs multi-tool orchestration beyond single-corpus Q&A, you can pair `:search` extractive segments with **[Agent Development Kit (ADK)](https://docs.cloud.google.com/gemini/platform/build/adk)** and Gemini Flash-Lite:

| Dimension | Built-In Agent Search (`:answer` / `:streamAnswer`) | Custom Agent (ADK + Gemini Flash-Lite + `:search` Tool) |
| :--- | :--- | :--- |
| **Engineering effort** | Minimal: turnkey citations, `groundingScore`, safety, and skip classifiers. | Moderate: you own prompt templates, citation formatting, and agent runtime. |
| **Grounding and citations** | Native top-level `groundingSpec` (`FILTERING_LEVEL_LOW`/`HIGH`) with UTF-8 byte-offset spans. | Custom grounding check or Vertex Grounding API required. |
| **Multi-tool workflows** | Single-corpus Q&A (DataStores attached to the Engine). | **Strongest fit:** combine Agent Search extractive segments with SQL, CRM, inventory APIs, or strict JSON output schemas. |
| **Cost profile at scale** | Predictable per-answer SKU under Configurable Pricing (public list `$2.00 / 1,000` Core answers; General Pricing meters differently) plus Redis summary caching ROI. | Token-priced (Gemini Flash-Lite can reduce unit cost on short extractive segments, plus Cloud Run or Agent Runtime hosting). |

---

## 4 Takeaways for Production Search Teams

1. **Decouple `:search` from `:answer` / `:streamAnswer`:** Render ranked links in ~200 ms, pass `session` + `queryId` + matching `query.text` (or full `unstructuredDocumentInfo` with inline `extractiveSegments`) to avoid duplicate Search billing, and set `disableGenerativeAnswerAddOn: true` on Step 1 `:search` on single-DataStore Configurable Pricing engines.
2. **Validate your exact `v1` wire schema:** Put `groundingSpec` at the top level of `AnswerQueryRequest` with `FILTERING_LEVEL_LOW`/`HIGH`, wrap `relevanceFilterSpec` fields in `RelevanceThresholdSpec` messages, and omit `searchAddonSpec` and `queryExpansionSpec` on multi-DataStore blended searches.
3. **Set answer language explicitly and parse UTF-8 byte offsets:** Pass `summarySpec.languageCode` or `answerGenerationSpec.answerLanguageCode`, check `answerSkippedReasons` even when `state == "SUCCEEDED"`, and slice citations on UTF-8 bytes.
4. **Keep `relevanceThreshold` at `LOW` and understand `pinUnexpandedResults`:** Avoid starving Stage 1 recall prematurely, and remember `pinUnexpandedResults: false` only interleaves expansion results when `orderBy` is set.

---

## Next Steps

- **Run the companion code:** Explore the decoupled Search, Answer, and StreamAnswer clients, proto-validated request builders, UTF-8 byte-safe citation parsers, and `pytest` suite in [`vais-production-patterns/01-search-and-ai-overview/`](https://github.com/chaotingxuan/vais-production-patterns/tree/main/01-search-and-ai-overview).
- **Boost your agent workflows with our open-standard Agent Skill:** If you build search apps using AI coding assistants (such as Antigravity, Claude Code, or Codex), add our unified open-standard skill to your workspace with `npx skills add chaotingxuan/vais-production-patterns -a antigravity`. It embeds live API references, wire-contract rules, and validation scripts right into your agent's context for Part 1's `:search` and `:streamAnswer` patterns.
- **Review the official docs:** Dive deeper into the [Agent Search documentation](https://docs.cloud.google.com/generative-ai-app-builder/docs), the [Discovery Engine REST API reference](https://docs.cloud.google.com/generative-ai-app-builder/docs/reference/rest), and [Agent Search pricing](https://cloud.google.com/generative-ai-app-builder/pricing).
- **Continue the series:** Read **Part 2: Hybrid Ingestion in Agent Search: Batch vs. Streaming Without Race Conditions** to design resilient batch and real-time indexing pipelines.
