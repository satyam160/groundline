"""Unit tests for evaluation metrics and golden_set.jsonl dataset integrity."""

from pathlib import Path

import pytest

from app.eval.dataset import EvalCase, load_golden_set
from app.eval.metrics import aggregate_metrics, evaluate_case, percentile
from app.generation.query_service import QueryResult, QueryStatus, QueryTimings
from app.generation.verifier import VerificationResult, VerifiedCitation
from app.retrieval.models import RetrievalConfig, RetrievedChunk


def _make_query_result(
    query: str,
    *,
    status: QueryStatus,
    chunks: list[RetrievedChunk],
    citation_valid: bool,
    latency_ms: float,
) -> QueryResult:
    return QueryResult(
        request_id="req-test",
        query=query,
        status=status,
        answer="Sample answer",
        citation_valid=citation_valid,
        citations=(
            [VerifiedCitation(chunk_id=chunks[0].chunk_id, quote="q", verified=citation_valid)]
            if chunks and status == "answered"
            else []
        ),
        retrieved_chunks=chunks,
        verification=VerificationResult(
            final_status=status,
            citation_valid=citation_valid,
        ),
        retrieval_config=RetrievalConfig(),
        max_rrf_score=chunks[0].rrf_score if chunks else 0.0,
        max_vector_similarity=chunks[0].vector_similarity if chunks else 0.0,
        timings=QueryTimings(retrieval_ms=5.0, generation_ms=latency_ms - 5.0, total_ms=latency_ms),
        prompt_version="v1",
    )


def _chunk(source_uri: str, heading: str, rank_idx: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"c-{rank_idx}",
        document_id=rank_idx,
        source_uri=source_uri,
        document_title=source_uri,
        chunk_index=rank_idx,
        heading=heading,
        content="Detailed reference content covering HNSW and RRF.",
        vector_rank=rank_idx,
        vector_similarity=0.8,
        lexical_rank=rank_idx,
        lexical_score=0.5,
        rrf_score=0.03,
    )


def test_metrics_aggregation_and_percentiles() -> None:
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95.0) == pytest.approx(38.5)

    c1 = EvalCase(
        case_id="Q1",
        query="Q1",
        should_refuse=False,
        expected_sources=["a.md"],
        expected_heading_contains="HNSW",
    )
    c2 = EvalCase(
        case_id="Q2",
        query="Q2",
        should_refuse=False,
        expected_sources=["b.md"],
        expected_heading_contains="Lifespan",
    )
    c3 = EvalCase(case_id="Q3", query="Q3", should_refuse=True)

    o1 = evaluate_case(
        c1,
        _make_query_result(
            "Q1",
            status="answered",
            chunks=[_chunk("docs/a.md", "HNSW Config", 1)],
            citation_valid=True,
            latency_ms=100.0,
        ),
    )
    o2 = evaluate_case(
        c2,
        _make_query_result(
            "Q2",
            status="answered",
            chunks=[_chunk("docs/other.md", "Unrelated", 1), _chunk("docs/b.md", "Lifespan", 2)],
            citation_valid=False,
            latency_ms=200.0,
        ),
    )
    o3 = evaluate_case(
        c3,
        _make_query_result(
            "Q3",
            status="insufficient_context",
            chunks=[],
            citation_valid=True,
            latency_ms=20.0,
        ),
    )

    metrics = aggregate_metrics([o1, o2, o3])
    assert metrics.hit_at_k == pytest.approx(1.0)
    assert metrics.mrr == pytest.approx(0.75)
    assert metrics.refusal_accuracy == pytest.approx(1.0)
    assert metrics.citation_validity == pytest.approx(0.5)
    assert metrics.overall_pass_rate == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert metrics.p50_latency_ms == pytest.approx(100.0)


def test_golden_set_dataset_integrity() -> None:
    root = Path(__file__).resolve().parent.parent
    cases = load_golden_set("eval/golden_set.jsonl", workspace_root=root)
    assert len(cases) >= 20

    answerable = [c for c in cases if not c.should_refuse]
    negative = [c for c in cases if c.should_refuse]
    assert len(answerable) >= 15
    assert len(negative) >= 5

    sample_docs = {p.name for p in (root / "data" / "sample_docs").glob("*.md")}
    for case in answerable:
        assert case.expected_sources, f"{case.case_id} missing expected_sources"
        for src in case.expected_sources:
            assert src in sample_docs, f"{case.case_id} references unknown doc {src}"
