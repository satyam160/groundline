"""Edge-case unit tests for deterministic citation verification."""

from app.generation.base import CitationCandidate, GroundedLLMResponse
from app.generation.verifier import extract_inline_chunk_ids, verify_citations
from app.retrieval.models import RetrievedChunk


def _retrieved() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="pgvec-a1b2c3:0001:deadbeef",
            document_id=1,
            source_uri="docs/pgvector.md",
            document_title="pgvector Guide",
            chunk_index=1,
            heading="Vector Storage and Dimension Constraints",
            content=(
                "Standard `vector` columns support up to 2,000 dimensions for `hnsw` indexes. "
                "When using `halfvec` columns, HNSW supports up to 4,000 dimensions. "
                "Use `Annotated[int, Depends(fn)]` or `ts_rank_cd(tsv, q, 32)` in `[0, 1)`."
            ),
            vector_rank=1,
            vector_similarity=0.84,
            lexical_rank=1,
            lexical_score=0.62,
            rrf_score=0.03278,
        )
    ]


def test_valid_verbatim_and_normalized_quotes_pass() -> None:
    chunks = _retrieved()
    raw = GroundedLLMResponse(
        status="answered",
        answer=(
            "Standard vector columns support 2,000 dimensions "
            "[pgvec-a1b2c3:0001:deadbeef], while halfvec supports 4,000."
        ),
        citations=[
            CitationCandidate(
                chunk_id="pgvec-a1b2c3:0001:deadbeef",
                quote="Standard vector columns support up to 2,000 dimensions for hnsw indexes.",
            )
        ],
    )
    res = verify_citations(raw, chunks, strict=True)
    assert res.citation_valid is True
    assert res.final_status == "answered"
    assert res.citations[0].verified is True


def test_ellipsis_quote_passes_when_ordered_segments_exist() -> None:
    chunks = _retrieved()
    raw = GroundedLLMResponse(
        status="answered",
        answer=(
            "Standard vector caps at 2,000 while halfvec reaches 4,000 "
            "[pgvec-a1b2c3:0001:deadbeef]."
        ),
        citations=[
            CitationCandidate(
                chunk_id="pgvec-a1b2c3:0001:deadbeef",
                quote=(
                    "Standard vector columns support up to 2,000 dimensions ... "
                    "HNSW supports up to 4,000 dimensions."
                ),
            )
        ],
    )
    res = verify_citations(raw, chunks, strict=True)
    assert res.citation_valid is True


def test_rejects_fabricated_chunk_id_and_ungrounded_quote() -> None:
    chunks = _retrieved()
    raw = GroundedLLMResponse(
        status="answered",
        answer="pgvector supports 16,000 dims [fake-000000:0009:11223344].",
        citations=[
            CitationCandidate(
                chunk_id="fake-000000:0009:11223344",
                quote="pgvector supports 16,000 dims.",
            ),
            CitationCandidate(
                chunk_id="pgvec-a1b2c3:0001:deadbeef",
                quote="This fabricated sentence is nowhere in the chunk text.",
            ),
        ],
    )
    res = verify_citations(raw, chunks, strict=True)
    assert res.citation_valid is False
    assert res.final_status == "verification_failed"
    assert "fake-000000:0009:11223344" in res.invalid_chunk_ids
    assert "pgvec-a1b2c3:0001:deadbeef" in res.ungrounded_quotes
    assert "fake-000000:0009:11223344" in res.invalid_inline_ids


def test_rejects_unlinked_inline_marker_and_empty_citations() -> None:
    chunks = _retrieved()
    raw = GroundedLLMResponse(
        status="answered",
        answer="HNSW supports 2,000 dims [pgvec-a1b2c3:0001:deadbeef].",
        citations=[],
    )
    res = verify_citations(raw, chunks, strict=True)
    assert res.citation_valid is False
    assert res.final_status == "verification_failed"
    assert "pgvec-a1b2c3:0001:deadbeef" in res.unlinked_inline_ids
    assert "answer_has_no_citations" in res.failure_reasons


def test_ignores_code_brackets_and_markdown_links_in_inline_scan() -> None:
    chunks = _retrieved()
    retrieved_ids = {c.chunk_id for c in chunks}
    answer = (
        "Use `Annotated[int, Depends(fn)]` with [docs link](https://example.com) and "
        "```\narr[0] = value[1]\n``` "
        "for indexing [pgvec-a1b2c3:0001:deadbeef]."
    )
    extracted = extract_inline_chunk_ids(answer, retrieved_ids)
    assert extracted == ["pgvec-a1b2c3:0001:deadbeef"]

    raw = GroundedLLMResponse(
        status="answered",
        answer=answer,
        citations=[
            CitationCandidate(
                chunk_id="pgvec-a1b2c3:0001:deadbeef",
                quote="Standard vector columns support up to 2,000 dimensions for hnsw indexes.",
            )
        ],
    )
    res = verify_citations(raw, chunks, strict=True)
    assert res.citation_valid is True


def test_insufficient_context_passes_without_citations() -> None:
    raw = GroundedLLMResponse(
        status="insufficient_context",
        answer="The indexed documentation does not cover Kafka.",
        citations=[],
    )
    res = verify_citations(raw, _retrieved(), strict=True)
    assert res.citation_valid is True
    assert res.final_status == "insufficient_context"


def test_non_strict_mode_flags_invalid_but_keeps_answered_status() -> None:
    raw = GroundedLLMResponse(
        status="answered",
        answer="Summary without matching quote [pgvec-a1b2c3:0001:deadbeef].",
        citations=[
            CitationCandidate(
                chunk_id="pgvec-a1b2c3:0001:deadbeef",
                quote="Completely ungrounded paraphrase.",
            )
        ],
    )
    res = verify_citations(raw, _retrieved(), strict=False)
    assert res.citation_valid is False
    assert res.final_status == "answered"
