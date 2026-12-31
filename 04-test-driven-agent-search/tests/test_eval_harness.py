"""Unit tests for Part 4: Test-Driven Google Cloud Agent Search evaluation & tuning harness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.eval_gate import QueryEvalCase, evaluate_quality_gate
from src.formula_guard import (
    build_formula_search_fields,
    extract_rank_signals,
    validate_ranking_expression,
)
from src.judge import (
    BusinessRuleConfig,
    CandidateDocument,
    apply_business_rule_post_grade,
    build_v2_judge_prompt,
    debiased_pairwise_judge,
)
from src.metrics import build_multi_system_pool, mrr_at_k, ndcg_at_k
from src.schema_auditor import audit_schema

_SCHEMA_ROOT = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
}


def test_synthetic_golden_fixture_loads_all_six_slices() -> None:
    fixture_path = Path(__file__).resolve().parent.parent / "data" / "synthetic_golden_queries.json"
    rows = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert len(rows) == 12
    slices = {r["slice"] for r in rows}
    assert slices == {"head", "compound", "intent_modifier", "ambiguity", "typo", "support_intent"}


def test_multi_system_pooling_and_duplicate_doc_id_ndcg_bound() -> None:
    pool = build_multi_system_pool(
        {"baseline": ["d1", "d2", "d3"], "candidate": ["d4", "d1", "d5"]},
        depth=3,
    )
    assert pool == ["d1", "d2", "d3", "d4", "d5"]

    judgments = {"d1": 1, "d2": 1, "d3": 0, "d4": 2, "d5": 0}
    base_ndcg = ndcg_at_k(["d1", "d2", "d3"], judgments, k=3)
    cand_ndcg = ndcg_at_k(["d4", "d1", "d5"], judgments, k=3)
    assert cand_ndcg > base_ndcg
    assert base_ndcg < 1.0
    assert mrr_at_k(["d4", "d1", "d5"], judgments, k=3, min_relevant_grade=2.0) == 1.0

    # Duplicate doc IDs or incomplete explicit pool must NEVER push NDCG above 1.0 (M5)
    dup_ndcg = ndcg_at_k(["d4", "d4", "d4"], judgments, k=3, ideal_pool_doc_ids=["d1"])
    assert dup_ndcg <= 1.0


def test_v2_business_rule_judge_alignment_and_pairwise_validation() -> None:
    rules = BusinessRuleConfig(max_local_radius_miles=100.0, min_headline_popularity=0.65)
    far_doc = CandidateDocument(
        doc_id="evt-far",
        title="Aurora Symphony",
        description="Arena concert in Dallas",
        lat=32.7767,
        lon=-96.7970,
        popularity_score=0.92,
        days_until_event=None,
    )
    # Grade 2 -> 1 and Grade 1 -> 0 on geo downgrade (M2 alignment!)
    g2, notes2 = apply_business_rule_post_grade(
        2, far_doc, origin_lat=30.2672, origin_lon=-97.7431, is_local_intent=True, rules=rules
    )
    assert g2 == 1 and any(n.startswith("geo_downgrade_") for n in notes2)

    g1, notes1 = apply_business_rule_post_grade(
        1, far_doc, origin_lat=30.2672, origin_lon=-97.7431, is_local_intent=True, rules=rules
    )
    assert g1 == 0 and any(n.startswith("geo_downgrade_") for n in notes1)

    prompt = build_v2_judge_prompt(
        "aurora symphony", far_doc, origin_lat=30.2672, origin_lon=-97.7431, rules=rules
    )
    assert "100 miles" in prompt and "Days Until Event: unknown" in prompt

    # Positional bias -> TIE; malformed verdict -> ValueError
    always_first = lambda q, first, second: "FIRST"
    assert debiased_pairwise_judge("q", {"id": "a"}, {"id": "b"}, always_first) == "TIE"
    with pytest.raises(ValueError, match="Malformed"):
        debiased_pairwise_judge("q", {"id": "a"}, {"id": "b"}, lambda q, a, b: "MAYBE")


def test_schema_auditor_enforces_key_properties_arrays_derived_and_all_quotas() -> None:
    bad_schema = {
        **_SCHEMA_ROOT,
        "properties": {
            "title": {
                "type": "string",
                "keyPropertyMapping": "title",
                "indexable": False,  # Illegal even when false!
                "searchable": True,  # Illegal on keyPropertyMapping!
                "weight": "very_high",
            },
            # Both high and very_high trigger single-concept pooling warning on verbose fields (M3)
            "ai_summary": {"type": "string", "searchable": True, "weight": "high"},
            "popularity_score": {"type": "number", "indexable": True, "retrievable": False},
            # Illegal searchable on object node
            "meta": {"type": "object", "searchable": True, "properties": {}},
            # Primitive array with illegal keyPropertyMapping annotation on items
            "categories": {
                "type": "array",
                "items": {"type": "string", "keyPropertyMapping": "category", "searchable": True},
            },
        },
        # derived_properties DO consume the 50-field quotas!
        "derived_properties": {
            f"d_{i}": {"type": "string", "searchable": True, "retrievable": True}
            for i in range(51)
        },
    }
    report = audit_schema(bad_schema, formula_custom_fields=["c.popularity_score"])
    assert not report.ok
    assert any("must not set 'indexable'" in e for e in report.errors)
    assert any("must not set 'searchable'" in e for e in report.errors)
    assert any("OBJECT parent nodes" in e for e in report.errors)
    assert any("Searchable leaf count" in e for e in report.errors)
    assert any("Retrievable leaf count" in e for e in report.errors)
    assert any("retrievable=false" in e for e in report.errors)
    assert any("single-concept pooling" in w for w in report.warnings)


def test_schema_auditor_accepts_clean_schema_under_quotas() -> None:
    clean_schema = {
        **_SCHEMA_ROOT,
        "properties": {
            "title": {"type": "string", "keyPropertyMapping": "title"},
            "display_code": {"type": "string", "searchable": True, "weight": "very_high"},
            "venue_name": {"type": "string", "searchable": True, "indexable": True, "weight": "high"},
            "popularity_score": {"type": "number", "indexable": True, "retrievable": True},
            # Verified exception: keyPropertyMapping='embedding_vector' is legal on outer array nodes
            "text_embedding": {
                "type": "array",
                "keyPropertyMapping": "embedding_vector",
                "items": {"type": "number"},
            },
        },
    }
    report = audit_schema(clean_schema, formula_custom_fields=["c.popularity_score"])
    assert report.ok
    assert report.indexable_leaf_count == 2


def test_schema_auditor_separate_prefix_partial_sayt_caps_and_custom_signal_regex() -> None:
    # 10 prefixMatchable + 10 partialMatchable + 3 saytCompatible must ALL pass (separate caps!)
    props = {f"p_{i}": {"type": "string", "prefixMatchable": True} for i in range(10)}
    props.update({f"m_{i}": {"type": "string", "partialMatchable": True} for i in range(10)})
    props.update({f"s_{i}": {"type": "string", "saytCompatible": True} for i in range(3)})
    ok_report = audit_schema({**_SCHEMA_ROOT, "properties": props})
    assert ok_report.ok
    assert ok_report.prefix_matchable_count == 10
    assert ok_report.partial_matchable_count == 10
    assert ok_report.sayt_compatible_count == 3

    # Adding 11th prefix, 11th partial, 4th sayt, and invalid c.123 identifier must fail
    props["p_10"] = {"type": "string", "prefixMatchable": True}
    props["m_10"] = {"type": "string", "partialMatchable": True}
    props["s_3"] = {"type": "string", "saytCompatible": True}
    bad_report = audit_schema(
        {**_SCHEMA_ROOT, "properties": props},
        formula_custom_fields=["c.123", "c._bad"],
    )
    assert not bad_report.ok
    assert any("prefixMatchable leaf count (11)" in e for e in bad_report.errors)
    assert any("partialMatchable leaf count (11)" in e for e in bad_report.errors)
    assert any("saytCompatible leaf count (4)" in e for e in bad_report.errors)
    assert any("c.123" in e and "identifier syntax" in e for e in bad_report.errors)
    assert any("c._bad" in e and "identifier syntax" in e for e in bad_report.errors)


def test_formula_guard_ast_catches_all_http400_traps_and_all_rank_inversions() -> None:
    # Misspelled built-in signal rejected (KNOWN_BUILTIN_SIGNALS is now enforced!)
    assert not validate_ranking_expression("1.0 * relevance_scroe").ok

    # Binary subtraction, unary -signal, unary +literal, exponentiation, wrong arity, unbalanced parens,
    # parenthesized k in rr(), and all unnegated 1-based ascending rank signals
    for bad_expr in [
        "relevance_score - 1.0",
        "relevance_score-keyword_similarity_score",
        "-relevance_score",
        "rr(-1.0 * default_rank, +2.0)",
        "rr(-1.0 * default_rank, (2.0))",  # parenthesized k rejected!
        "relevance_score ** 2",
        "rr(fill_nan(c.popularity_score, 0.0), -5.0)",  # nested comma + negative k!
        "rr(-1.0 * default_rank)",  # wrong arity
        "(1.0 * relevance_score",  # unbalanced paren
        "1.0 * c.123",  # illegal custom signal identifier
        "1.0 * c._private",  # illegal leading underscore
        "1.0 * c.nested.field",  # nested custom signal
        "1.0 * topicality_rank",  # unnegated ascending rank signal (M4)
        "1.0 * base_rank",  # unnegated base_rank alias
        "1.0 * freshness_rank",  # unnegated freshness_rank
        "1.0 * log(default_rank)",  # positive monotonic log(default_rank) still inverts!
    ]:
        res = validate_ranking_expression(bad_expr)
        assert not res.ok, f"Expected failure for {bad_expr!r}"

    # Parenthesized negation, negated monotonic log/exp, and camelCase/PascalCase built-ins pass!
    assert validate_ranking_expression("rr(-1.0 * (default_rank), 2.0)").ok
    assert validate_ranking_expression("-1.0 * log(default_rank)").ok
    assert validate_ranking_expression("-1.0 * exp(topicality_rank)").ok
    assert validate_ranking_expression("1.0 * bm25Score + 0.5 * RelevanceScore").ok

    # Small pool warning works even with nested fill_nan inside rr(..., 60.0)
    ok = validate_ranking_expression(
        "1.0 * rr(-1.0 * default_rank, 60.0) + 0.05 * rr(fill_nan(c.popularity_score, 0.0), 60.0) + 0.01 * is_nan(c.popularity_score)",
        expected_pool_size=10,
    )
    assert ok.ok
    assert ok.custom_signals == ["c.popularity_score"]
    assert any("compresses dynamic range" in w for w in ok.warnings)
    assert any("1.0 when NaN" in w for w in ok.warnings)

    fields = build_formula_search_fields(
        "1.0 * rr(-1.0 * default_rank, 2.0) + 0.06 * rr(semantic_similarity_score, 2.0)"
    )
    assert fields["rankingExpressionBackend"] == "RANK_BY_FORMULA"


def test_extract_rank_signals_and_ci_quality_gate_blocks_ndcg_and_mrr_regression() -> None:
    parsed = extract_rank_signals(
        {
            "id": "evt-1",
            "rankSignals": {
                "defaultRank": 1,
                "boostingFactor": 0.1,
                "keywordSimilarityScore": 4.2,
                "semanticSimilarityScore": 0.89,
                "precomputedExpressionValues": [0.77, 0.42],
                "customSignals": [{"name": "c.popularity_score", "value": 0.95}],
            },
        }
    )
    assert parsed["default_rank"] == 1.0
    assert parsed["precomputed_expression_values"] == [0.77, 0.42]
    assert parsed["custom_signals"]["c.popularity_score"] == 0.95

    cases = [
        QueryEvalCase("q1", "aurora symphony", "head", {"d1": 2, "d2": 1, "d3": 0}),
        QueryEvalCase("q2", "cheap", "ambiguity", {"d4": 2, "d5": 0}),
    ]
    baseline = {"q1": ["d1", "d2", "d3"], "q2": ["d4", "d5"]}
    noisy_override = {"q1": ["d2", "d1", "d3"], "q2": ["d5", "d4"]}

    # Gate checks BOTH NDCG@10 and MRR@10 (M1)
    gate = evaluate_quality_gate(
        cases,
        baseline,
        noisy_override,
        k=10,
        max_global_ndcg_regression=1.0,  # relax NDCG to verify MRR gate triggers independently!
        max_slice_ndcg_regression=1.0,
        max_global_mrr_regression=0.005,
        max_slice_mrr_regression=0.03,
    )
    assert not gate.passed
    assert gate.mrr_delta < 0
    assert any("Global MRR@10 regressed" in f for f in gate.failures)
    assert any("MRR@10 regressed" in f for f in gate.failures)
