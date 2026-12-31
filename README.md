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
- Portable [`agentskills.io`](https://agentskills.io) skill (`SKILL.md` + 5 lazy-loaded `references/*.md` playbooks + 4 standalone Python stdlib CLI validators in `scripts/`) that helps AI coding tools generate wire-accurate Discovery Engine `v1` / `v1beta` code and run deterministic local checks with zero third-party dependencies and zero network calls.

#### Install the Agent Skill in Your Coding Tool
```bash
# Install across Antigravity, Claude Code, Codex, Gemini CLI, Cursor, or Copilot
npx skills add chaotingxuan/vais-production-patterns

# Or target a specific agent
npx skills add chaotingxuan/vais-production-patterns -a antigravity
npx skills add chaotingxuan/vais-production-patterns -a claude-code
npx skills add chaotingxuan/vais-production-patterns -a codex
npx skills add chaotingxuan/vais-production-patterns -a gemini-cli
```

Prefer a manual install without `npx`? Clone this repo and copy `skills/google-cloud-agent-search/` into your project (or user-global) skills directory:
- **Antigravity / Codex / Gemini CLI / Cursor / Copilot**: `.agents/skills/google-cloud-agent-search/`
- **Claude Code**: `.claude/skills/google-cloud-agent-search/`

#### Using the Agent Skill
- **Automatic activation**: Once installed, your coding agent reads `SKILL.md` automatically whenever your prompt involves Google Cloud Agent Search / Discovery Engine `v1`/`v1beta` APIs, `:search`/`:answer`, `ImportDocuments`, `UpdateDocument`, JSON Schema design, `RANK_BY_FORMULA`, or multilingual DataStore provisioning.
- **Explicit invocation**: You can also trigger it directly in a prompt (for example, *"Use the `google-cloud-agent-search` skill to..."* or `/google-cloud-agent-search` in tools that support slash-skill commands).
- **Progressive disclosure**: To keep context lean, `SKILL.md` stays compact (~100 lines) and instructs the agent to load only the specific `references/01..05` playbook needed for your current task, then run the matching `scripts/*.py` validator before finishing.

**Example Prompts to Try**
- *"Use the `google-cloud-agent-search` skill to build a decoupled two-step `:search` → `:streamAnswer` client with UTF-8 byte-offset citations and no double LLM billing."*
- *"Audit `schema.json` against Discovery Engine `v1` quotas, `keyPropertyMapping`, `embedding_vector` dimensions, and `c.popularity_score` ranking coupling."*
- *"Check this `RANK_BY_FORMULA` expression for rank-polarity inversions and small-pool `rr()` compression before we deploy it."*
- *"Design a hybrid BigQuery `ImportDocuments` + streaming `UpdateDocument` pipeline (or 5-step in-place schema reset) and validate the ingestion plan."*
- *"Generate `/v1beta/` `CreateDataStore` + `/v1/` `CreateEngine` payloads for a 6-language fan-out gateway using numeric project numbers."*

#### Run the 4 Skill Validators Directly (Local Dev or CI/CD)
All four scripts under `skills/google-cloud-agent-search/scripts/` run standalone using Python 3.10+ stdlib only (pass `--json` for CI gates; exit `0` = pass, `1` = validation error):

```bash
SKILL_DIR="skills/google-cloud-agent-search"

# 1. Audit a Discovery Engine v1 JSON Schema + custom formula signal coupling
python3 "$SKILL_DIR/scripts/audit_schema.py" path/to/schema.json --formula-fields c.popularity_score --json

# 2. Validate a RANK_BY_FORMULA expression (use -e for leading '-' expressions, or '-' for stdin)
python3 "$SKILL_DIR/scripts/validate_formula.py" \
  -e "1.0 * rr(-1.0 * default_rank, 2.0) + 0.05 * fill_nan(c.popularity_score, 0.0)" --pool-size 20 --json

# 3. Validate BigQuery/GCS/Inline ImportDocuments, UpdateDocument, or 5-step schema reset plans
python3 "$SKILL_DIR/scripts/check_import_plan.py" path/to/ingestion_plan.json --json

# 4. Validate REST wire payloads (adds full protobuf ParseDict checks when google-cloud-discoveryengine is installed;
#    pass --strict-proto in CI to fail closed if the SDK is missing)
python3 "$SKILL_DIR/scripts/check_wire_payload.py" --endpoint search path/to/search_payload.json --strict-proto --json
python3 "$SKILL_DIR/scripts/check_wire_payload.py" --endpoint create_datastore --api-version v1beta path/to/ds.json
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
