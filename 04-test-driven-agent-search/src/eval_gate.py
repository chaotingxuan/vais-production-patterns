"""Automated CI Quality-Gate runner for Test-Driven Google Cloud Agent Search.

Compares a candidate search configuration against the OOTB `default_rank`
baseline across stratified query slices (head, compound, intent_modifier,
ambiguity, typo, support_intent) and fails the build if aggregate or slice
NDCG@10 OR MRR@10 regresses past configured tolerances.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .metrics import mrr_at_k, ndcg_at_k


@dataclass(frozen=True)
class QueryEvalCase:
    """Single golden benchmark query with pooled ground-truth relevance grades."""

    query_id: str
    query: str
    slice_name: str
    judgments: Mapping[str, float]


@dataclass
class SliceComparison:
    slice_name: str
    query_count: int
    baseline_ndcg: float
    candidate_ndcg: float
    baseline_mrr: float
    candidate_mrr: float

    @property
    def ndcg_delta(self) -> float:
        return round(self.candidate_ndcg - self.baseline_ndcg, 6)

    @property
    def mrr_delta(self) -> float:
        return round(self.candidate_mrr - self.baseline_mrr, 6)


@dataclass
class QualityGateReport:
    """Pass/fail CI gate verdict comparing candidate search config vs. baseline."""

    passed: bool
    k: int
    baseline_ndcg: float
    candidate_ndcg: float
    baseline_mrr: float
    candidate_mrr: float
    slice_reports: list[SliceComparison] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def ndcg_delta(self) -> float:
        return round(self.candidate_ndcg - self.baseline_ndcg, 6)

    @property
    def mrr_delta(self) -> float:
        return round(self.candidate_mrr - self.baseline_mrr, 6)


def evaluate_quality_gate(
    cases: Sequence[QueryEvalCase],
    baseline_runs: Mapping[str, Sequence[str]],
    candidate_runs: Mapping[str, Sequence[str]],
    *,
    k: int = 10,
    max_global_ndcg_regression: float = 0.002,
    max_slice_ndcg_regression: float = 0.02,
    max_global_mrr_regression: float = 0.005,
    max_slice_mrr_regression: float = 0.03,
) -> QualityGateReport:
    """Evaluate baseline vs. candidate ranked IDs and enforce global & slice NDCG/MRR gates."""
    if not cases:
        raise ValueError("At least one QueryEvalCase is required.")

    b_ndcgs: list[float] = []
    c_ndcgs: list[float] = []
    b_mrrs: list[float] = []
    c_mrrs: list[float] = []
    by_slice: dict[str, list[tuple[float, float, float, float]]] = {}

    for case in cases:
        b_ids = baseline_runs.get(case.query_id, ())
        c_ids = candidate_runs.get(case.query_id, ())
        b_n = ndcg_at_k(b_ids, case.judgments, k=k)
        c_n = ndcg_at_k(c_ids, case.judgments, k=k)
        b_m = mrr_at_k(b_ids, case.judgments, k=k)
        c_m = mrr_at_k(c_ids, case.judgments, k=k)
        b_ndcgs.append(b_n)
        c_ndcgs.append(c_n)
        b_mrrs.append(b_m)
        c_mrrs.append(c_m)
        by_slice.setdefault(case.slice_name, []).append((b_n, c_n, b_m, c_m))

    avg_b_ndcg = round(sum(b_ndcgs) / len(b_ndcgs), 6)
    avg_c_ndcg = round(sum(c_ndcgs) / len(c_ndcgs), 6)
    avg_b_mrr = round(sum(b_mrrs) / len(b_mrrs), 6)
    avg_c_mrr = round(sum(c_mrrs) / len(c_mrrs), 6)

    failures: list[str] = []
    global_ndcg_delta = round(avg_c_ndcg - avg_b_ndcg, 6)
    if global_ndcg_delta < -max_global_ndcg_regression:
        failures.append(
            f"Global NDCG@{k} regressed by {global_ndcg_delta:+.4f} "
            f"(baseline={avg_b_ndcg:.4f}, candidate={avg_c_ndcg:.4f}, "
            f"tolerance=-{max_global_ndcg_regression:.4f})."
        )

    global_mrr_delta = round(avg_c_mrr - avg_b_mrr, 6)
    if global_mrr_delta < -max_global_mrr_regression:
        failures.append(
            f"Global MRR@{k} regressed by {global_mrr_delta:+.4f} "
            f"(baseline={avg_b_mrr:.4f}, candidate={avg_c_mrr:.4f}, "
            f"tolerance=-{max_global_mrr_regression:.4f})."
        )

    slice_reports: list[SliceComparison] = []
    for slice_name in sorted(by_slice):
        rows = by_slice[slice_name]
        n = len(rows)
        s_comp = SliceComparison(
            slice_name=slice_name,
            query_count=n,
            baseline_ndcg=round(sum(r[0] for r in rows) / n, 6),
            candidate_ndcg=round(sum(r[1] for r in rows) / n, 6),
            baseline_mrr=round(sum(r[2] for r in rows) / n, 6),
            candidate_mrr=round(sum(r[3] for r in rows) / n, 6),
        )
        slice_reports.append(s_comp)
        if s_comp.ndcg_delta < -max_slice_ndcg_regression:
            failures.append(
                f"Slice '{slice_name}' NDCG@{k} regressed by {s_comp.ndcg_delta:+.4f} "
                f"(tolerance=-{max_slice_ndcg_regression:.4f})."
            )
        if s_comp.mrr_delta < -max_slice_mrr_regression:
            failures.append(
                f"Slice '{slice_name}' MRR@{k} regressed by {s_comp.mrr_delta:+.4f} "
                f"(tolerance=-{max_slice_mrr_regression:.4f})."
            )

    return QualityGateReport(
        passed=len(failures) == 0,
        k=k,
        baseline_ndcg=avg_b_ndcg,
        candidate_ndcg=avg_c_ndcg,
        baseline_mrr=avg_b_mrr,
        candidate_mrr=avg_c_mrr,
        slice_reports=slice_reports,
        failures=failures,
    )
