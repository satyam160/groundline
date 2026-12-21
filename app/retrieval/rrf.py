"""Pure Reciprocal Rank Fusion (RRF) math and pre-generation refusal logic."""

from dataclasses import dataclass

from app.retrieval.models import RefusalDecision, RetrievalConfig, RetrievedChunk


def rrf_contribution(rank: int | None, weight: float, rrf_k: int) -> float:
    """Compute a single retriever's RRF contribution (`weight / (rrf_k + rank)`)."""
    if rank is None or rank <= 0 or weight <= 0.0:
        return 0.0
    return weight / float(rrf_k + rank)


def compute_rrf_score(
    *,
    vector_rank: int | None,
    lexical_rank: int | None,
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    lexical_weight: float = 1.0,
) -> float:
    """Compute Reciprocal Rank Fusion score matching the PostgreSQL SQL CTE."""
    return rrf_contribution(vector_rank, vector_weight, rrf_k) + rrf_contribution(
        lexical_rank, lexical_weight, rrf_k
    )


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    """Intermediate candidate record for pure-Python RRF verification."""

    chunk_id: str
    score: float


def fuse_ranked_lists(
    *,
    vector_results: list[RankedCandidate],
    lexical_results: list[RankedCandidate],
    top_k: int = 5,
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    lexical_weight: float = 1.0,
) -> list[dict[str, float | int | str | None]]:
    """Fuse ranked vector and lexical candidate lists via RRF."""
    vector_map = {
        item.chunk_id: (idx, item.score) for idx, item in enumerate(vector_results, start=1)
    }
    lexical_map = {
        item.chunk_id: (idx, item.score) for idx, item in enumerate(lexical_results, start=1)
    }

    all_ids = set(vector_map) | set(lexical_map)
    fused: list[dict[str, float | int | str | None]] = []
    for chunk_id in all_ids:
        v_rank, v_sim = vector_map.get(chunk_id, (None, 0.0))
        l_rank, l_score = lexical_map.get(chunk_id, (None, 0.0))
        score = compute_rrf_score(
            vector_rank=v_rank,
            lexical_rank=l_rank,
            rrf_k=rrf_k,
            vector_weight=vector_weight,
            lexical_weight=lexical_weight,
        )
        fused.append(
            {
                "chunk_id": chunk_id,
                "vector_rank": v_rank,
                "vector_similarity": v_sim,
                "lexical_rank": l_rank,
                "lexical_score": l_score,
                "rrf_score": score,
            }
        )

    fused.sort(
        key=lambda row: (
            -float(row["rrf_score"] or 0.0),
            -float(row["vector_similarity"] or 0.0),
            -float(row["lexical_score"] or 0.0),
            str(row["chunk_id"]),
        )
    )
    return fused[:top_k]


def evaluate_refusal_threshold(
    chunks: list[RetrievedChunk],
    config: RetrievalConfig,
) -> RefusalDecision:
    """Short-circuit before LLM generation when retrieval confidence is insufficient."""
    if not chunks:
        return RefusalDecision(
            should_refuse=True,
            reason="no_chunks_retrieved",
            max_rrf_score=0.0,
            max_vector_similarity=0.0,
            max_lexical_score=0.0,
        )

    max_rrf = max(c.rrf_score for c in chunks)
    max_vec = max(c.vector_similarity for c in chunks)
    max_lex = max(c.lexical_score for c in chunks)

    if max_rrf < config.min_rrf_score:
        return RefusalDecision(
            should_refuse=True,
            reason=(
                f"max_rrf_score ({max_rrf:.5f}) below min_rrf_score "
                f"({config.min_rrf_score:.5f})"
            ),
            max_rrf_score=max_rrf,
            max_vector_similarity=max_vec,
            max_lexical_score=max_lex,
        )

    # Guard against single-keyword lexical noise when semantic vector similarity is weak.
    if max_vec < config.min_vector_similarity and max_lex < config.min_lexical_override_score:
        return RefusalDecision(
            should_refuse=True,
            reason=(
                f"max_vector_similarity ({max_vec:.3f}) below {config.min_vector_similarity:.3f} "
                f"without strong lexical override "
                f"({max_lex:.3f} < {config.min_lexical_override_score:.3f})"
            ),
            max_rrf_score=max_rrf,
            max_vector_similarity=max_vec,
            max_lexical_score=max_lex,
        )

    return RefusalDecision(
        should_refuse=False,
        reason=None,
        max_rrf_score=max_rrf,
        max_vector_similarity=max_vec,
        max_lexical_score=max_lex,
    )
