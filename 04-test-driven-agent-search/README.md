# Part 4: Test-Driven Google Cloud Agent Search — Evaluation & Tuning Harness

Companion code for **Part 4: Test-Driven Agent Search: Benchmarks, LLM Judges & Safe Rank Tuning**.

## What This Module Demonstrates
1. **Stratified Synthetic Golden Benchmarks (`data/synthetic_golden_queries.json`, `src/metrics.py`)**: Covers six query slices (head, compound, intent modifier, ambiguity, typo, support intent) with multi-system pooling and duplicate-safe NDCG@K / MRR@K calculations bounded to `[0.0, 1.0]`.
2. **V1 vs. V2 Business-Rule LLM-as-a-Judge (`src/judge.py`)**: Encodes domain rules (geographic radius downgrade `2 -> 1` and `1 -> 0`, headline vs. tribute popularity tie-breaking, long-horizon future-event freshness) plus strict symmetric response-flipping to neutralize positional bias.
3. **Discovery Engine `v1` Schema Auditor (`src/schema_auditor.py`)**: Validates JSON Schema 2020-12 root keywords (`$schema`, `type: "object"`), rejects `weight`, `searchable`, and explicit `indexable` on `keyPropertyMapping` fields (including primitive array `items`, while allowing `"keyPropertyMapping": "embedding_vector"` on outer arrays), warns on verbose fields with `weight: "high"` OR `"very_high"` (single-concept pooling applies to both), walks `derived_properties`, enforces all verified quotas (`50` indexable / `50` searchable / `50` retrievable / `10` `prefixMatchable` / `10` `partialMatchable` / `3` `saytCompatible` / `1,000` total nodes), and verifies `c.<field>` numeric signals stay `retrievable=true`.
4. **AST-Based `RANK_BY_FORMULA` Guard & `rankSignals` Parser (`src/formula_guard.py`)**: Uses a recursive-descent parser matching Discovery Engine `v1` formula grammar (`+`, `*`, parens, negative numeric literals, exact function arity), enforces `KNOWN_BUILTIN_SIGNALS` and `^c\.[a-zA-Z][a-zA-Z0-9_]*$`, catches nested `rr(expr, k <= 0)` and sign inversion across all 1-based ascending rank signals (`default_rank`/`base_rank`, `topicality_rank`, `pctr_rank`, `freshness_rank`), and parses `SearchResult.rankSignals` (including `precomputedExpressionValues`).
5. **CI Quality Gate (`src/eval_gate.py`)**: Blocks pull requests when a custom formula or schema edit regresses global or per-slice **NDCG@10** or **MRR@10** against the OOTB `default_rank` baseline.

*(Note: This module provides the reusable evaluation harness, pre-flight schema/formula guards, and CI quality gate; the 4-stage tuning workflow described in Section 3 is a conceptual iteration loop that runs candidate sweeps through this harness.)*

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```
