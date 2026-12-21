"""Unit tests for Reciprocal Rank Fusion math and retrieval refusal thresholds."""

import pytest

from app.retrieval.models import RetrievalConfig, RetrievedChunk
from app.retrieval.rrf import (
    RankedCandidate,
    compute_rrf_score,
    evaluate_refusal_threshold,
    fuse_ranked_lists,
    rrf_contribution,
)


def _chunk(
    chunk_id: str,
    *,
    rrf_score: float,
    vector_similarity: float,
    lexical_score: float,
    vector_rank: int | None = 1,
    lexical_rank: int | None = 1,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=1,
        source_uri="docs/test.md",
        document_title="Test",
        chunk_index=0,
        heading="Heading",
        content="Sample chunk body.",
        vector_rank=vector_rank,
        vector_similarity=vector_similarity,
        lexical_rank=lexical_rank,
        lexical_score=lexical_score,
        rrf_score=rrf_score,
    )


def test_rrf_formula_exact_values() -> None:
    assert rrf_contribution(None, 1.0, 60) == 0.0
    assert rrf_contribution(1, 1.0, 60) == pytest.approx(1.0 / 61.0)
    assert compute_rrf_score(vector_rank=1, lexical_rank=1, rrf_k=60) == pytest.approx(2.0 / 61.0)
    assert compute_rrf_score(
        vector_rank=2,
        lexical_rank=5,
        rrf_k=60,
        vector_weight=1.5,
        lexical_weight=0.5,
    ) == pytest.approx((1.5 / 62.0) + (0.5 / 65.0))


def test_fuse_ranked_lists_combines_disjoint_and_overlapping_ranks() -> None:
    vec = [
        RankedCandidate("c_vec_only", 0.91),
        RankedCandidate("c_both", 0.88),
        RankedCandidate("c_low", 0.72),
    ]
    lex = [
        RankedCandidate("c_both", 0.65),
        RankedCandidate("c_lex_only", 0.61),
    ]

    fused = fuse_ranked_lists(vector_results=vec, lexical_results=lex, top_k=4, rrf_k=60)
    assert [row["chunk_id"] for row in fused] == [
        "c_both",
        "c_vec_only",
        "c_lex_only",
        "c_low",
    ]
    assert fused[0]["vector_rank"] == 2
    assert fused[0]["lexical_rank"] == 1
    assert fused[0]["rrf_score"] == pytest.approx((1.0 / 62.0) + (1.0 / 61.0))
    assert fused[1]["lexical_rank"] is None
    assert fused[2]["vector_rank"] is None


def test_refusal_thresholds() -> None:
    cfg = RetrievalConfig(
        min_rrf_score=0.015,
        min_vector_similarity=0.45,
        min_lexical_override_score=0.25,
    )

    empty_decision = evaluate_refusal_threshold([], cfg)
    assert empty_decision.should_refuse is True
    assert empty_decision.reason == "no_chunks_retrieved"

    low_rrf = evaluate_refusal_threshold(
        [_chunk("c1", rrf_score=0.012, vector_similarity=0.80, lexical_score=0.0)],
        cfg,
    )
    assert low_rrf.should_refuse is True
    assert low_rrf.reason is not None and "min_rrf_score" in low_rrf.reason

    weak_vector_and_noise_lexical = evaluate_refusal_threshold(
        [_chunk("c1", rrf_score=0.01639, vector_similarity=0.25, lexical_score=0.09)],
        cfg,
    )
    assert weak_vector_and_noise_lexical.should_refuse is True

    # Strong exact identifier lexical hit should override weak vector similarity.
    strong_lexical_override = evaluate_refusal_threshold(
        [_chunk("c1", rrf_score=0.01639, vector_similarity=0.35, lexical_score=0.42)],
        cfg,
    )
    assert strong_lexical_override.should_refuse is False

    strong_both = evaluate_refusal_threshold(
        [_chunk("c1", rrf_score=0.03279, vector_similarity=0.78, lexical_score=0.51)],
        cfg,
    )
    assert strong_both.should_refuse is False
