# Reference 01: Search + AI Overviews API Patterns (Discovery Engine `v1`)

Load this reference when building or debugging `:search`, `:answer`, `:streamAnswer`, AI Overview citations, skipped reasons, language precedence, Stage 1 recall knobs, or per-request `searchAddonSpec` FinOps.

## 1. Choosing the Right Endpoint & Avoiding Duplicate Search Billing

| Endpoint (`v1` REST) | Execution Model | Preamble Field | Key Constraints |
| :--- | :--- | :--- | :--- |
| `SearchService` `:search` (`contentSearchSpec.summarySpec`) | Synchronous (blocks ranked links 2–4 s) | `summarySpec.modelPromptSpec.preamble` | Mutually exclusive with `SearchRequest.session` (`INVALID_ARGUMENT`). |
| `ConversationalSearchService` `:answer` (`AnswerQuery`) | Decoupled Step 2 after `:search` | `answerGenerationSpec.promptSpec.preamble` | Top-level `groundingSpec`; `maxRephraseSteps` up to 5 (keep `<= 1` + `relatedQuestionsSpec.enable=false` for Core LLM pricing on ENTERPRISE). |
| `ConversationalSearchService` `:streamAnswer` (`StreamAnswerQuery`) | Server-streaming JSON array (`[{...}, {...}]`) | `answerGenerationSpec.promptSpec.preamble` | Enforces `maxRephraseSteps <= 1`. Must parse chunked JSON array frames strictly (error on truncated stream or mid-stream `{"error": ...}`). |

### Zero-Double-Billing Two-Step Pattern
1. **Step 1 (`:search`):** Pass `"session": "projects/{project}/locations/{loc}/collections/default_collection/dataStores/{ds}/sessions/-"` (or engine path) + `"sessionSpec": {"searchResultPersistenceCount": 5}`. On single-DataStore Configurable Pricing engines, also set `searchAddonSpec.disableGenerativeAnswerAddOn = true` so Step 1 does not trigger generative billing.
2. **Step 2 (`:answer` / `:streamAnswer`):** Pass the returned `sessionInfo.name` as `session`, `sessionInfo.queryId` as `query.queryId`, and the **matching `query.text`**.
3. **Inline Fallback (`searchSpec.searchResultList`):** Only when Step 1 session/queryId are absent. Clear `session` and `queryId` on fallback. Never emit bare `{"document": "..."}`; emit `unstructuredDocumentInfo` (with inline `extractiveSegments` or `documentContexts`) or `chunkInfo`.

```json
{
  "query": { "text": "distributed systems reliability", "queryId": "q_123" },
  "session": "projects/123456789012/locations/global/collections/default_collection/engines/my-eng/sessions/sess_abc",
  "groundingSpec": {
    "includeGroundingSupports": true,
    "filteringLevel": "FILTERING_LEVEL_LOW"
  },
  "answerGenerationSpec": {
    "modelSpec": { "modelVersion": "stable" },
    "promptSpec": { "preamble": "Write a concise response citing individual sources." },
    "includeCitations": true,
    "answerLanguageCode": "en"
  },
  "queryUnderstandingSpec": {
    "queryRephraserSpec": { "disable": false, "maxRephraseSteps": 1 }
  },
  "relatedQuestionsSpec": { "enable": false }
}
```

## 2. Answer Language Precedence
`SearchRequest.languageCode` sets search retrieval locale ONLY — it is never passed into summary/answer language resolution.
- **`:search` (`summarySpec`) single-store standard path:** `summarySpec.languageCode` -> `DataStore.languageInfo` -> auto-detected query language -> `"en"`.
- **`:search` (`summarySpec`) structured / blended / chunked path:** `summarySpec.languageCode` -> auto-detected query language -> `DataStore.languageInfo` -> `"en"`.
- **`:answer` / `:streamAnswer`:** `answerGenerationSpec.answerLanguageCode` -> auto-detected query language -> `DataStore.languageInfo` (**empty on Engine-level calls**) -> `"en"`.
- **Rule:** Always set `summarySpec.languageCode` or `answerGenerationSpec.answerLanguageCode` explicitly when deterministic output language is required.

## 3. Citations & Exhaustive Skipped-Reason Handling
- **No `"SKIPPED"` `Answer.State`:** Skipped answers return `state: "SUCCEEDED"` with empty `answerText` and non-empty `answerSkippedReasons`. Always check `answerSkippedReasons` first.
- **UTF-8 Byte Offsets:** `citations[].startIndex`/`endIndex` and `groundingSupports[].startIndex`/`endIndex` are `int64` UTF-8 byte offsets serialized as JSON strings (omitted when `0`). Slice on `text.encode("utf-8")[start:end].decode("utf-8")`.
- **`:search` Summary Citations:** Slice `summaryWithMetadata.summary` (not `summaryText` with `[1]` markers); default omitted proto3 `referenceIndex` to `0`; prefer `references[].uri` over `references[].document`.
- **Skipped-Reason Enums (11 `SummarySkippedReason` + 12 `AnswerSkippedReason`):**
  - Hide card silently (`INFO`): `ADVERSARIAL_QUERY_IGNORED`, `JAIL_BREAKING_QUERY_IGNORED`, `NON_SUMMARY_SEEKING_QUERY_IGNORED`, `NON_ANSWER_SEEKING_QUERY_IGNORED` (and `_V2`), `CUSTOMER_POLICY_VIOLATION` (Both endpoints), `USER_DEFINED_CLASSIFICATION_QUERY_IGNORED`, `UNHELPFUL_ANSWER`.
  - Hide card (`WARNING`): `POTENTIAL_POLICY_VIOLATION`.
  - Show subtle notice (`INFO`): `OUT_OF_DOMAIN_QUERY_IGNORED`, `NO_RELEVANT_CONTENT`, `LOW_GROUNDED_ANSWER` (`:answer`).
  - Keep links + optional async retry (`WARNING`): `TIME_OUT` (`:search`).
  - Alert on-call ops (`ERROR`): `LLM_ADDON_NOT_ENABLED` (`:search`).

## 4. Recall, Expansion & Extractive Knobs
- **`pinUnexpandedResults`:** Default `false`; applies only to `queryExpansionSpec.condition="AUTO"` (never synonym Controls); changes ordering ONLY when `orderBy` is non-empty. `queryExpansionSpec` is rejected on multi-DataStore blended searches.
- **`relevanceThreshold` & `relevanceFilterSpec`:** Stage 1 pre-rerank filter (`LOWEST` disables, `LOW` recommended baseline, `MEDIUM`/`HIGH` stricter). `relevanceFilterSpec` uses outer fields **`keywordSearchThreshold`** and **`semanticSearchThreshold`**, each wrapping a `RelevanceThresholdSpec` message (`{"keywordSearchThreshold": {"relevanceThreshold": "LOW"}, "semanticSearchThreshold": {"semanticRelevanceThreshold": 0.25}}`), never bare floats.
- **Extractive Segments:** For `CONTENT_REQUIRED` stores, use `extractiveContentSpec.maxExtractiveSegmentCount: 2` + `returnExtractiveSegmentScore: true` (keep `maxExtractiveAnswerCount: 0` on chunked stores).

## 5. `searchAddonSpec` FinOps Rules
- Single-DataStore Configurable Pricing engines only (rejected on multi-DataStore blended searches).
- Do NOT use `v1beta` `PersonalizationSpec` for billing control.
- Inline `summarySpec` forces Semantic add-on billing even if `disableSemanticAddOn: true`.
- Passing `session` triggers Generative Answer billing unless `disableGenerativeAnswerAddOn: true`.
- `disableKpiPersonalizationAddOn: true` disables BOTH KPI reranking and personalization.
