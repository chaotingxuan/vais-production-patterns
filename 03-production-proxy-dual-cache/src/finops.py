"""Per-request Configurable Pricing FinOps router using public v1 `searchAddonSpec`.

Verified Discovery Engine v1 billing rules encoded here:
  1. Use `SearchRequest.searchAddonSpec` (NOT v1beta `PersonalizationSpec`,
     which does not suppress KPI & Personalization add-on billing).
  2. Requesting generative answers (`summarySpec` or `session` without
     `disableGenerativeAnswerAddOn=True`) forces Semantic add-on billing even
     when `disableSemanticAddOn=True`.
  3. Passing `session` alone triggers generative answer billing unless
     `disableGenerativeAnswerAddOn=True`.
  4. Trade-off: setting `disableKpiPersonalizationAddOn=True` disables BOTH
     non-personalized KPI reranking and per-user personalization for that query.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class QueryIntentClass(str, Enum):
    TYPEAHEAD = "typeahead"
    EXACT_LOOKUP = "exact_lookup"
    DISCOVERY = "discovery"
    CONVERSATIONAL = "conversational"


@dataclass(frozen=True)
class AddonDecision:
    """Resulting `searchAddonSpec` flags and expected billed add-ons."""

    search_addon_spec: dict[str, bool]
    billed_semantic: bool
    billed_kpi_p13n: bool
    billed_generative_answer: bool


_DISCOVERY_PREFIXES = ("best ", "top ", "things to do", "what ", "where ", "family ", "romantic ", "near ")


def classify_query_intent(
    query: str,
    *,
    is_typeahead: bool = False,
    include_summary: bool = False,
) -> QueryIntentClass:
    """Server-side intent classifier so untrusted clients cannot control FinOps billing tiers."""
    if is_typeahead:
        return QueryIntentClass.TYPEAHEAD
    if include_summary:
        return QueryIntentClass.CONVERSATIONAL
    q_clean = " ".join(query.strip().lower().split())
    words = q_clean.split()
    if len(words) >= 4 or any(q_clean.startswith(p) for p in _DISCOVERY_PREFIXES) or "?" in q_clean:
        return QueryIntentClass.DISCOVERY
    return QueryIntentClass.EXACT_LOOKUP


def build_search_addon_spec(
    intent: QueryIntentClass,
    *,
    personalized: bool = False,
    request_summary: bool = False,
    has_session: bool = False,
    has_explicit_order_by: bool = False,
) -> AddonDecision:
    """Compute public v1 `searchAddonSpec` flags for cost-aware query routing."""
    if request_summary and has_session:
        raise ValueError(
            "Discovery Engine v1 SearchRequest forbids setting both `summarySpec` and `session` "
            "(INVALID_ARGUMENT). Use `summarySpec` for single-step inline summaries, or `session` "
            "(with disableGenerativeAnswerAddOn=True) for two-step :search -> :answer."
        )
    # Generative add-on is only actually invoked when summarySpec or session is present.
    generative_feature_requested = request_summary or has_session
    want_gen = request_summary or (intent == QueryIntentClass.CONVERSATIONAL and generative_feature_requested)
    want_semantic = want_gen or intent in (QueryIntentClass.DISCOVERY, QueryIntentClass.CONVERSATIONAL)
    # Explicit orderBy disables KPI/P13n reranking anyway; disable add-on cleanly.
    # Note: disableKpiPersonalizationAddOn=True disables BOTH KPI reranking and personalization.
    want_p13n = personalized and not has_explicit_order_by and (
        intent != QueryIntentClass.TYPEAHEAD
    )

    disable_gen = not want_gen
    disable_semantic = not want_semantic
    disable_p13n = not want_p13n

    spec = {
        "disableSemanticAddOn": disable_semantic,
        "disableKpiPersonalizationAddOn": disable_p13n,
        "disableGenerativeAnswerAddOn": disable_gen,
    }

    # Generative answer add-on is billed only when summarySpec/session is sent AND not disabled.
    gen_actually_billed = generative_feature_requested and not disable_gen
    # Requesting generative answers forces Semantic billing even if disableSemanticAddOn=True.
    semantic_actually_billed = (not disable_semantic) or gen_actually_billed
    p13n_actually_billed = not disable_p13n

    return AddonDecision(
        search_addon_spec=spec,
        billed_semantic=semantic_actually_billed,
        billed_kpi_p13n=p13n_actually_billed,
        billed_generative_answer=gen_actually_billed,
    )


def apply_addon_spec(payload: dict[str, Any], decision: AddonDecision) -> dict[str, Any]:
    """Attach `searchAddonSpec` to a Discovery Engine v1 SearchRequest payload."""
    updated = dict(payload)
    updated["searchAddonSpec"] = dict(decision.search_addon_spec)
    return updated
