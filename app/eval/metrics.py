"""Pure evaluation metrics: Hit@K, MRR, Refusal Accuracy, Citation Validity, p50/p95."""

import math
from typing import Literal

from pydantic import BaseModel, Field

from app.eval.dataset import EvalCase
from app.generation.query_service import QueryResult
from app.generation.verifier import VerifiedCitation
from app.retrieval.models import RetrievedChunk


class EvalCaseOutcome(BaseModel):
    """Evaluated outcome for a single golden dataset query."""

    case_id: str
    category: str
    query_text: str
    should_refuse: bool
    expected_sources: list[str] = Field(default_factory=list)
    actual_status: Literal["answered", "insufficient_context", "verification_failed"]
    hit: bool
    reciprocal_rank: float
    refusal_correct: bool
    citation_valid: bool | None
    passed: bool
    answer: str | None = None
    failure_reason: str | None = None
    max_rrf_score: float
    latency_ms: float
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    citations: list[VerifiedCitation] = Field(default_factory=list)


class EvalAggregateMetrics(BaseModel):
    """Aggregate benchmark metrics across an evaluation run."""

    total_cases: int
    answerable_cases: int
    negative_cases: int
    hit_at_k: float
    mrr: float
    refusal_accuracy: float
    citation_validity: float
    overall_pass_rate: float
    p50_latency_ms: float
    p95_latency_ms: float


def source_matches(source_uri: str, expected_sources: list[str]) -> bool:
    """Match either full source URI or filename suffix against expected sources."""
    norm_uri = source_uri.replace("\\", "/").lower()
    base_name = norm_uri.rsplit("/", 1)[-1]
    for exp in expected_sources:
        norm_exp = exp.replace("\\", "/").lower()
        if norm_uri == norm_exp or base_name == norm_exp or norm_uri.endswith(f"/{norm_exp}"):
            return True
    return False


def is_relevant_chunk(chunk: RetrievedChunk, case: EvalCase) -> bool:
    """Determine whether a retrieved chunk satisfies a golden case's source and section target."""
    if case.should_refuse or not case.expected_sources:
        return False
    if not source_matches(chunk.source_uri, case.expected_sources):
        return False

    if case.expected_heading_contains:
        if case.expected_heading_contains.lower() in chunk.heading.lower():
            return True
        lower_content = chunk.content.lower()
        return bool(
            case.expected_terms and any(t.lower() in lower_content for t in case.expected_terms)
        )
    return True


def evaluate_case(case: EvalCase, result: QueryResult) -> EvalCaseOutcome:
    """Score a single QueryResult against its golden ground-truth expectation."""
    if case.should_refuse:
        refusal_correct = result.status == "insufficient_context"
        failure = (
            None
            if refusal_correct
            else f"expected insufficient_context refusal, got {result.status}"
        )
        return EvalCaseOutcome(
            case_id=case.case_id,
            category=case.category,
            query_text=case.query,
            should_refuse=True,
            expected_sources=case.expected_sources,
            actual_status=result.status,
            hit=False,
            reciprocal_rank=0.0,
            refusal_correct=refusal_correct,
            citation_valid=None,
            passed=refusal_correct,
            answer=result.answer,
            failure_reason=failure,
            max_rrf_score=result.max_rrf_score,
            latency_ms=result.timings.total_ms,
            retrieved_chunks=result.retrieved_chunks,
            citations=result.citations,
        )

    first_relevant_rank: int | None = None
    for idx, chunk in enumerate(result.retrieved_chunks, start=1):
        if is_relevant_chunk(chunk, case):
            first_relevant_rank = idx
            break

    hit = first_relevant_rank is not None
    rr = 1.0 / float(first_relevant_rank) if first_relevant_rank is not None else 0.0
    refusal_correct = result.status != "insufficient_context"
    passed = hit and result.status == "answered" and result.citation_valid

    reasons: list[str] = []
    if not hit:
        reasons.append("relevant_chunk_missing_from_top_k")
    if result.status == "insufficient_context":
        reasons.append(f"false_refusal ({result.refusal_reason or 'threshold'})")
    elif result.status == "verification_failed":
        reasons.append(f"citation_verification_failed ({result.refusal_reason or 'unverified'})")
    elif not result.citation_valid:
        reasons.append("invalid_citations")

    return EvalCaseOutcome(
        case_id=case.case_id,
        category=case.category,
        query_text=case.query,
        should_refuse=False,
        expected_sources=case.expected_sources,
        actual_status=result.status,
        hit=hit,
        reciprocal_rank=rr,
        refusal_correct=refusal_correct,
        citation_valid=result.citation_valid,
        passed=passed,
        answer=result.answer,
        failure_reason="; ".join(reasons) if reasons else None,
        max_rrf_score=result.max_rrf_score,
        latency_ms=result.timings.total_ms,
        retrieved_chunks=result.retrieved_chunks,
        citations=result.citations,
    )


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile over numeric values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def aggregate_metrics(outcomes: list[EvalCaseOutcome]) -> EvalAggregateMetrics:
    """Aggregate Hit@K, MRR, Refusal Accuracy, Citation Validity, and latency percentiles."""
    total = len(outcomes)
    answerable = [o for o in outcomes if not o.should_refuse]
    negative = [o for o in outcomes if o.should_refuse]

    hit_at_k = (
        sum(1 for o in answerable if o.hit) / float(len(answerable)) if answerable else 0.0
    )
    mrr = (
        sum(o.reciprocal_rank for o in answerable) / float(len(answerable))
        if answerable
        else 0.0
    )
    refusal_accuracy = (
        sum(1 for o in negative if o.refusal_correct) / float(len(negative))
        if negative
        else 1.0
    )

    attempted_generation = [
        o for o in answerable if o.actual_status in ("answered", "verification_failed")
    ]
    citation_validity = (
        sum(1 for o in attempted_generation if o.citation_valid is True)
        / float(len(attempted_generation))
        if attempted_generation
        else 0.0
    )
    overall_pass_rate = sum(1 for o in outcomes if o.passed) / float(total) if total else 0.0

    latencies = [o.latency_ms for o in outcomes]
    return EvalAggregateMetrics(
        total_cases=total,
        answerable_cases=len(answerable),
        negative_cases=len(negative),
        hit_at_k=round(hit_at_k, 4),
        mrr=round(mrr, 4),
        refusal_accuracy=round(refusal_accuracy, 4),
        citation_validity=round(citation_validity, 4),
        overall_pass_rate=round(overall_pass_rate, 4),
        p50_latency_ms=round(percentile(latencies, 50.0), 2),
        p95_latency_ms=round(percentile(latencies, 95.0), 2),
    )
