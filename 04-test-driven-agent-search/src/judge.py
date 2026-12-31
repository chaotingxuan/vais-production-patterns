"""Business-rule LLM-as-a-Judge harness (V1 text baseline vs. V2 domain rules) and debiasing.

Demonstrates two key lessons from production Agent Search benchmarking:
  1. Generic text-relevance prompts (V1) suffer from the "LLM Echo Chamber Effect"
     and miss domain constraints like geographic radius and entity popularity.
  2. Encoding hard business rules into the judge rubric (V2) plus positional
     response-flipping creates an audit-defensible relevance benchmark.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

_VALID_PAIRWISE_VERDICTS = frozenset({"FIRST", "SECOND", "TIE"})


@dataclass(frozen=True)
class CandidateDocument:
    """Normalized search candidate supplied to the evaluator."""

    doc_id: str
    title: str
    description: str
    lat: float | None = None
    lon: float | None = None
    popularity_score: float = 0.0
    days_until_event: int | None = None
    is_tribute_or_minor: bool = False


@dataclass(frozen=True)
class BusinessRuleConfig:
    """Explicit marketplace visibility rules injected into the V2 judge."""

    max_local_radius_miles: float = 100.0
    min_headline_popularity: float = 0.65
    # Reflects long-horizon event sales (e.g., stadium tours booked >1 year out)
    # without penalizing far-future dates prematurely.
    max_unpenalized_future_days: int = 5000


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in miles between two WGS84 coordinates."""
    radius_miles = 3958.7613
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * radius_miles * math.asin(min(1.0, math.sqrt(a)))


def build_v2_judge_prompt(
    query: str,
    candidate: CandidateDocument,
    *,
    origin_lat: float | None = None,
    origin_lon: float | None = None,
    rules: BusinessRuleConfig | None = None,
) -> str:
    """Build a structured V2 business-rule grading prompt for Gemini Flash / Pro."""
    cfg = rules or BusinessRuleConfig()
    distance_str = "unknown"
    if (
        origin_lat is not None
        and origin_lon is not None
        and candidate.lat is not None
        and candidate.lon is not None
    ):
        distance_str = f"{haversine_miles(origin_lat, origin_lon, candidate.lat, candidate.lon):.1f} miles"

    days_str = "unknown" if candidate.days_until_event is None else str(candidate.days_until_event)

    return (
        "You are an expert search relevance judge. Grade the candidate document on a strict "
        "0-2 scale (0 = Irrelevant, 1 = Partially Relevant, 2 = Highly Relevant).\n\n"
        f"Query: {query}\n"
        f"Candidate Title: {candidate.title}\n"
        f"Candidate Description: {candidate.description}\n"
        f"Distance From User: {distance_str}\n"
        f"Popularity Score (0-1): {candidate.popularity_score:.2f}\n"
        f"Days Until Event: {days_str}\n\n"
        "Mandatory Domain Business Rules (V2):\n"
        f"1. Geographic Proximity: If distance exceeds {cfg.max_local_radius_miles:.0f} miles "
        "for a local-intent query, downgrade by 1 grade (grade 2 -> 1, grade 1 -> 0; max grade 1).\n"
        f"2. Popularity Tie-Breaker: Major tours (popularity >= {cfg.min_headline_popularity:.2f}) "
        "must outrank local tribute acts or minor plays sharing similar titles.\n"
        f"3. Temporal Freshness: Do NOT penalize future events within "
        f"{cfg.max_unpenalized_future_days} days; mark past/expired events (<0 days) as 0.\n"
        'Return JSON: {"grade": 0|1|2, "reason": "..."}'
    )


def apply_business_rule_post_grade(
    base_text_grade: int,
    candidate: CandidateDocument,
    *,
    origin_lat: float | None = None,
    origin_lon: float | None = None,
    is_local_intent: bool = True,
    rules: BusinessRuleConfig | None = None,
) -> tuple[int, list[str]]:
    """Deterministic business-rule verifier paired with V1 text grades for CI reproducibility."""
    cfg = rules or BusinessRuleConfig()
    grade = max(0, min(2, base_text_grade))
    notes: list[str] = []

    if candidate.days_until_event is not None and candidate.days_until_event < 0:
        return 0, ["expired_event"]

    if (
        is_local_intent
        and grade > 0
        and origin_lat is not None
        and origin_lon is not None
        and candidate.lat is not None
        and candidate.lon is not None
    ):
        dist = haversine_miles(origin_lat, origin_lon, candidate.lat, candidate.lon)
        if dist > cfg.max_local_radius_miles:
            # Matches V2 prompt: downgrade by 1 grade (2 -> 1, 1 -> 0; max grade 1).
            grade = max(0, min(grade - 1, 1))
            notes.append(f"geo_downgrade_{dist:.0f}mi")

    if grade == 2 and candidate.is_tribute_or_minor and candidate.popularity_score < cfg.min_headline_popularity:
        grade = 1
        notes.append("popularity_tribute_cap")

    return grade, notes


def debiased_pairwise_judge(
    query: str,
    doc_a: dict[str, Any],
    doc_b: dict[str, Any],
    scorer: Callable[[str, dict[str, Any], dict[str, Any]], str],
) -> str:
    """Neutralize LLM positional bias via symmetric response-flipping (A/B and B/A).

    `scorer(query, first, second)` must return 'FIRST', 'SECOND', or 'TIE' (raises
    ValueError on malformed verdicts). Inconsistent winners collapse to 'TIE'.
    """
    forward = scorer(query, doc_a, doc_b)
    reversed_vote = scorer(query, doc_b, doc_a)

    if forward not in _VALID_PAIRWISE_VERDICTS:
        raise ValueError(f"Malformed forward verdict {forward!r}; expected one of {sorted(_VALID_PAIRWISE_VERDICTS)}.")
    if reversed_vote not in _VALID_PAIRWISE_VERDICTS:
        raise ValueError(
            f"Malformed reversed verdict {reversed_vote!r}; expected one of {sorted(_VALID_PAIRWISE_VERDICTS)}."
        )

    mapped_fwd = {"FIRST": "A", "SECOND": "B", "TIE": "TIE"}[forward]
    mapped_rev = {"FIRST": "B", "SECOND": "A", "TIE": "TIE"}[reversed_vote]

    if mapped_fwd == mapped_rev:
        return mapped_fwd
    return "TIE"
