# Google Cloud Agent Search: Production Best Practices — Companion Code

Companion code repository for the 5-part Medium series **Google Cloud Agent Search: Production Best Practices**, covering how to architect, ingest, serve, evaluate, and scale **Agent Search on Gemini Enterprise Agent Platform** (**Google Cloud Agent Search**, Discovery Engine `v1` / `v1beta`) in production.

> **Disclaimer:** This is a personal open-source project. All architectures, schemas, synthetic datasets, and benchmarks use anonymized reference archetypes and public Google Cloud Discovery Engine `v1` / `v1beta` APIs. Opinions and implementations are my own and do not represent official Google Cloud documentation or any specific customer deployment.

---

## Complete 5-Part Series & Companion Modules

| Part | Medium Article | Companion Module | Status |
| :--- | :--- | :--- | :--- |
| **Part 1** | *Google Cloud Agent Search + AI Overviews: API Patterns Beyond the Quickstart* | [`01-search-and-ai-overview/`](./01-search-and-ai-overview/) | **Available** |
| **Part 2** | *Hybrid Ingestion in Agent Search: Batch vs. Streaming Without Race Conditions* | [`02-hybrid-ingestion-pipeline/`](./02-hybrid-ingestion-pipeline/) | **Available** |
| **Part 3** | *The Production Proxy Pattern for Agent Search: Pagination, Dual-Cache & FinOps* | [`03-production-proxy-dual-cache/`](./03-production-proxy-dual-cache/) | **Available** |
| **Part 4** | *Test-Driven Agent Search: Benchmarks, LLM Judges & Safe Rank Tuning* | [`04-test-driven-agent-search/`](./04-test-driven-agent-search/) | **Available** |
| **Part 5** | *Architecting Multilingual Agent Search at 400M+ Scale* | [`05-multilingual-fanout-gateway/`](./05-multilingual-fanout-gateway/) | **Available** |

---

## Module Overview

### `01-search-and-ai-overview/` — Search + AI Overviews Production API Patterns
- Decoupled, pooled-async zero-double-billing two-step `:search` → `:answer` / `:streamAnswer` client (`src/client.py`, `src/specs.py`) persisting results via `sessions/-` + `queryId`, top-level `groundingSpec` (`FILTERING_LEVEL_LOW`/`HIGH`), `RelevanceThresholdSpec` wrappers, valid `unstructuredDocumentInfo` fallback entries, and single- vs. multi-DataStore guards.
- Explicit answer-language controls (`summarySpec.languageCode`, `answerGenerationSpec.answerLanguageCode`), exhaustive 11+12 skipped-reason policy (`src/fallbacks.py`), UTF-8 byte-offset citation parser (including `groundingSupports` and `:search` summary citations), and Built-in Answer vs. ADK + Gemini Flash-Lite router.

### `02-hybrid-ingestion-pipeline/` — Hybrid Batch + Streaming Ingestion
- Verified Discovery Engine `v1` batch limit validator (`src/batch_planner.py`: `128 GiB` BigQuery, `100` URI patterns / up to `1,000 × 2 GiB` structured GCS, decimal `200 MB` unstructured GCS, `100` Inline) with two-way `FULL` ↔ `INCREMENTAL` LRO guards.
- Streaming `UpdateDocument` (`PATCH`) & `DeleteDocument` builders (`src/streaming_writer.py`) guarding against `allowMissing=true` + `updateMask` (silent `NOT_FOUND`), enforcing top-level-only `updateMask` paths, bounded monotonic `<= 1 QPS/doc` coalescing with retry-safe acks, upsert + delete-tombstone watermark replay starting at warehouse export time, and an immutable schema reset planner (`src/schema_migration.py`) with JSON Schema 2020-12 root validation and mandatory `PurgeDocuments` LRO polling barrier.

### `03-production-proxy-dual-cache/` — Production Search Proxy & Dual-Cache Serving
- Async FastAPI Ranked-IDs facade (`src/app.py`, `schema_retrievable_minimal.json`) with filter-literal injection escaping, cached off-loop OAuth + pooled `httpx.AsyncClient`, fail-closed AES-256-GCM AEAD HATEOAS cursors binding full SHA-256 query params + `target_page` + `personalized` (`src/pagination.py`), and DataStore-specific reranker-cliff guards (`400` Structured, `120` Unstructured, `300` Blended).
- Fail-open `redis.asyncio` dual-cache (`src/cache.py`, `src/cdc_consumer.py`) with persistent Plane 1 hydration + read-through + monotonic `updated_at` CAS + delete handling, AI Summary caching, `attributionToken` stripping on shared hits, and server-side `SearchRequest.searchAddonSpec` FinOps routing (`src/finops.py`).

### `04-test-driven-agent-search/` — Test-Driven Agent Search Evaluation & Tuning Harness
- Multi-system pooled, duplicate-safe IR metrics (`src/metrics.py`, `data/synthetic_golden_queries.json`) and V2 business-rule LLM-as-a-Judge with strict symmetric response-flipping (`src/judge.py`).
- Complete Discovery Engine `v1` Schema Auditor (`src/schema_auditor.py`, covering `keyPropertyMapping`, arrays, `derived_properties`, and all 50/10/3/1,000 quotas), recursive-descent AST `RANK_BY_FORMULA` validator + `rankSignals` parser (`src/formula_guard.py`), and CI global + per-slice **NDCG@10 and MRR@10** regression gate (`src/eval_gate.py`).

### `05-multilingual-fanout-gateway/` — Language-Partitioned Fan-Out Gateway & RRF Merger
- Per-language DataStore provisioning (`src/provision_datastores.py`) targeting `/v1beta/` for `CreateDataStore` (`DataStore.languageInfo`) + `/v1/` for `CreateEngine` with LRO polling, `NO_CONTENT` default matching `data/synthetic_catalog.jsonl`, and multilingual embedding-slot guidance for `library-ds-en`.
- Pooled-async dual-mode `dataStoreSpecs` gateway (`src/gateway.py`) using numeric `GCP_PROJECT_NUMBER`, partial-failure isolation, full `document.name` keying, and within-stream deduplicated weighted Reciprocal Rank Fusion (`src/rrf.py`).

### `tests/test_wire_contracts.py` — Shared Wire-Contract Suite
- Validates every generated REST payload across all 5 modules (and automatically runs `google.protobuf.json_format.ParseDict(..., ignore_unknown_fields=False)` whenever `google-cloud-discoveryengine` is installed).

### `skills/google-cloud-agent-search/` — Open-Standard Agent Skill (Antigravity, Claude Code, Codex, Gemini CLI)
- Portable `agentskills.io` skill (`SKILL.md` + 5 lazy-loaded `references/*.md` playbooks + 4 standalone stdlib-only CLI validators in `scripts/`) that teaches AI coding agents to avoid common Discovery Engine `v1`/`v1beta` wire-contract pitfalls and run deterministic local checks (`audit_schema.py`, `validate_formula.py`, `check_import_plan.py`, `check_wire_payload.py`).

#### Install the Agent Skill in Your Coding Tool
```bash
# Install across Antigravity, Claude Code, Codex, Gemini CLI, Cursor, or Copilot
npx skills add chaotingxuan/vais-production-patterns

# Or target a specific agent
npx skills add chaotingxuan/vais-production-patterns -a antigravity
npx skills add chaotingxuan/vais-production-patterns -a claude-code
npx skills add chaotingxuan/vais-production-patterns -a codex
npx skills add chaotingxuan/vais-production-patterns -a gemini-cli

# Or install manually into your project workspace:
#   Antigravity / Codex / Gemini CLI / Cursor / Copilot -> .agents/skills/google-cloud-agent-search/
#   Claude Code                                         -> .claude/skills/google-cloud-agent-search/
```

---

## Quick Start (Run All 5 Test Suites, Wire Contracts & Skill Verification Locally)

```bash
for mod in \
  01-search-and-ai-overview \
  02-hybrid-ingestion-pipeline \
  03-production-proxy-dual-cache \
  04-test-driven-agent-search \
  05-multilingual-fanout-gateway; do
  echo "=== Testing $mod ==="
  (cd "$mod" && python3 -m venv .venv && source .venv/bin/activate && pip install -q -r requirements.txt && pytest -v)
done

# Run Agent Skill structure, security & CLI validator tests (stdlib only)
pytest -v tests/test_skill.py

# Run shared wire-contract suite (strict protobuf descriptor verification via ParseDict)
pip install -q -r requirements-dev.txt \
  -r 03-production-proxy-dual-cache/requirements.txt \
  -r 05-multilingual-fanout-gateway/requirements.txt
STRICT_PROTO_CONTRACTS=1 pytest -v tests/test_wire_contracts.py
```

---

## License

Licensed under the [Apache License 2.0](./LICENSE).
