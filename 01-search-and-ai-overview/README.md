# Part 1: Google Cloud Agent Search + AI Overviews: API Patterns Beyond the Quickstart

Companion code for **Part 1: Google Cloud Agent Search + AI Overviews: API Patterns Beyond the Quickstart**.

## What This Module Demonstrates
1. **Decoupled Two-Step `:search` → `:answer` / `:streamAnswer` (`src/config.py`, `src/client.py`)**: Separates `search_step1()` (~200ms instant links) from `answer_step2()` and incremental REST JSON-array `stream_answer_step2()`, reusing Step 1 results via `session` + `queryId` (with `sessionSpec.searchResultPersistenceCount`) or valid `unstructuredDocumentInfo` `searchResultList` entries with inline `extractiveSegments`.
2. **Proto-Exact Discovery Engine `v1` Request Builders (`src/specs.py`)**:
   - Top-level `groundingSpec` on `AnswerQueryRequest` with exact `FILTERING_LEVEL_LOW` / `FILTERING_LEVEL_HIGH` enums + `safetySpec`.
   - `RelevanceThresholdSpec` wrapper messages for `relevanceFilterSpec` (never bare floats).
   - Single-DataStore vs. multi-DataStore blended engine guards for `searchAddonSpec` and `queryExpansionSpec`, plus `:streamAnswer` `maxRephraseSteps <= 1` enforcement.
   - Explicit answer-language controls (`summarySpec.languageCode` on `:search`, `answerGenerationSpec.answerLanguageCode` on `:answer` / `:streamAnswer`).
3. **UTF-8 Byte-Safe Citations & Exhaustive Skipped-Reason Router (`src/fallbacks.py`)**: Handles all 11 `SummarySkippedReason` and 12 `AnswerSkippedReason` enums (checking `answerSkippedReasons` on `state: "SUCCEEDED"`), parses `unstructuredDocumentInfo` / `chunkInfo` references, `groundingSupports`, and `:search` `summaryWithMetadata`, and slices citations by UTF-8 byte offsets.
4. **Production Async Hygiene (`src/client.py`)**: Caches ADC OAuth tokens refreshed off the event loop (`asyncio.to_thread`) and shares a pooled `httpx.AsyncClient`.

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```
