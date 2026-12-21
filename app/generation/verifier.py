"""Deterministic citation membership, quote-span, and inline-marker verifier."""

import re
from typing import Literal

from pydantic import BaseModel, Field

from app.generation.base import CitationCandidate, GroundedLLMResponse
from app.retrieval.models import RetrievedChunk

_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_INLINE_BRACKET_RE = re.compile(
    r"(?<![A-Za-z0-9_])\[([A-Za-z0-9_:-]+(?:\s*,\s*[A-Za-z0-9_:-]+)*)\](?!\()"
)
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class VerifiedCitation(BaseModel):
    """Citation paired with deterministic verification status and chunk provenance."""

    chunk_id: str
    quote: str
    verified: bool
    reason: str | None = None
    source_uri: str | None = None
    heading: str | None = None


class VerificationResult(BaseModel):
    """Complete deterministic grounding audit for a generated response."""

    final_status: Literal["answered", "insufficient_context", "verification_failed"]
    citation_valid: bool
    citations: list[VerifiedCitation] = Field(default_factory=list)
    invalid_chunk_ids: list[str] = Field(default_factory=list)
    ungrounded_quotes: list[str] = Field(default_factory=list)
    invalid_inline_ids: list[str] = Field(default_factory=list)
    unlinked_inline_ids: list[str] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)


def normalize_for_grounding(text: str) -> str:
    """Normalize whitespace, quotes, and inline markdown backticks for quote matching."""
    cleaned = (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("`", "")
        .replace("**", "")
    )
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _looks_like_citation_token(token: str, retrieved_ids: set[str]) -> bool:
    if token in retrieved_ids:
        return True
    if ":" in token or "_" in token:
        return True
    if re.match(r"^(?:chunk|doc|c)[-_:]?\d+", token, re.IGNORECASE):
        return True
    return bool("-" in token and any(ch.isdigit() for ch in token))


def extract_inline_chunk_ids(answer: str, retrieved_ids: set[str]) -> list[str]:
    """Extract inline `[chunk_id]` markers outside code fences and inline code spans."""
    stripped = _CODE_FENCE_RE.sub(" ", answer)
    stripped = _INLINE_CODE_RE.sub(" ", stripped)

    found: list[str] = []
    seen: set[str] = set()
    for match in _INLINE_BRACKET_RE.finditer(stripped):
        raw_group = match.group(1)
        for part in raw_group.split(","):
            token = part.strip()
            if not token:
                continue
            if _looks_like_citation_token(token, retrieved_ids) and token not in seen:
                seen.add(token)
                found.append(token)
    return found


def _ordered_token_coverage(quote_tokens: list[str], content_tokens: list[str]) -> float:
    """Compute fraction of quote tokens matched in order within content_tokens."""
    if not quote_tokens or not content_tokens:
        return 0.0
    q_idx = 0
    for c_tok in content_tokens:
        if c_tok == quote_tokens[q_idx]:
            q_idx += 1
            if q_idx == len(quote_tokens):
                break
    return q_idx / float(len(quote_tokens))


def _has_contiguous_anchor(
    quote_tokens: list[str], content_tokens: list[str], window: int = 3
) -> bool:
    if len(quote_tokens) < window or len(content_tokens) < window:
        return False
    content_windows = {
        tuple(content_tokens[i : i + window]) for i in range(len(content_tokens) - window + 1)
    }
    for i in range(len(quote_tokens) - window + 1):
        if tuple(quote_tokens[i : i + window]) in content_windows:
            return True
    return False


def quote_matches_chunk(quote: str, chunk: RetrievedChunk) -> tuple[bool, str | None]:
    """Deterministically verify that `quote` grounds against `chunk`."""
    norm_quote = normalize_for_grounding(quote).strip(". ")
    if not norm_quote:
        return False, "empty_quote"

    quote_tokens = _TOKEN_RE.findall(norm_quote)
    if len(norm_quote) < 8 and len(quote_tokens) < 2:
        return False, "quote_too_short"

    norm_content = normalize_for_grounding(chunk.content)
    norm_combined = normalize_for_grounding(f"{chunk.heading} {chunk.content}")

    if norm_quote in norm_content:
        return True, None

    # Allow quotes spanning section heading into body only if body tokens also appear.
    if chunk.heading and norm_quote in norm_combined:
        content_tokens_set = set(_TOKEN_RE.findall(norm_content))
        if any(tok in content_tokens_set for tok in quote_tokens):
            return True, None

    # Support explicit ellipsis elisions (`...` or `…`) if all segments appear in order.
    if "..." in quote or "\u2026" in quote:
        segments = [
            normalize_for_grounding(seg).strip(". ")
            for seg in re.split(r"\.\.\.|\u2026", quote)
        ]
        non_empty = [seg for seg in segments if len(seg) >= 4]
        if non_empty:
            pos = 0
            all_found = True
            for seg in non_empty:
                idx = norm_content.find(seg, pos)
                if idx == -1:
                    all_found = False
                    break
                pos = idx + len(seg)
            if all_found:
                return True, None

    # Fuzzy token-order fallback for minor punctuation variance (requires >= 4 tokens & anchor).
    if len(quote_tokens) >= 4:
        content_tokens = _TOKEN_RE.findall(norm_content)
        coverage = _ordered_token_coverage(quote_tokens, content_tokens)
        if coverage >= 0.85 and _has_contiguous_anchor(quote_tokens, content_tokens, window=3):
            return True, None

    return False, "quote_not_found_in_chunk"


def _verify_single_citation(
    cand: CitationCandidate,
    chunk_map: dict[str, RetrievedChunk],
) -> VerifiedCitation:
    chunk = chunk_map.get(cand.chunk_id)
    if chunk is None:
        return VerifiedCitation(
            chunk_id=cand.chunk_id,
            quote=cand.quote,
            verified=False,
            reason="chunk_id_not_in_retrieved_set",
        )

    matched, reason = quote_matches_chunk(cand.quote, chunk)
    return VerifiedCitation(
        chunk_id=cand.chunk_id,
        quote=cand.quote,
        verified=matched,
        reason=reason,
        source_uri=chunk.source_uri,
        heading=chunk.heading,
    )


def verify_citations(
    raw: GroundedLLMResponse,
    retrieved_chunks: list[RetrievedChunk],
    *,
    strict: bool = True,
) -> VerificationResult:
    """Verify citation IDs, quote spans, and inline answer markers deterministically."""
    if raw.status == "insufficient_context":
        return VerificationResult(
            final_status="insufficient_context",
            citation_valid=True,
        )

    chunk_map = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    retrieved_ids = set(chunk_map)

    verified_list: list[VerifiedCitation] = []
    invalid_chunk_ids: list[str] = []
    ungrounded_quotes: list[str] = []
    failure_reasons: list[str] = []

    for cand in raw.citations:
        v_cit = _verify_single_citation(cand, chunk_map)
        verified_list.append(v_cit)
        if not v_cit.verified:
            if v_cit.reason == "chunk_id_not_in_retrieved_set":
                invalid_chunk_ids.append(cand.chunk_id)
            else:
                ungrounded_quotes.append(cand.chunk_id)

    cited_ids = {c.chunk_id for c in raw.citations}
    inline_ids = extract_inline_chunk_ids(raw.answer, retrieved_ids)
    invalid_inline_ids = [cid for cid in inline_ids if cid not in retrieved_ids]
    unlinked_inline_ids = [
        cid for cid in inline_ids if cid in retrieved_ids and cid not in cited_ids
    ]

    if not raw.citations:
        failure_reasons.append("answer_has_no_citations")
    if invalid_chunk_ids:
        failure_reasons.append(f"invalid_chunk_ids: {', '.join(invalid_chunk_ids)}")
    if ungrounded_quotes:
        failure_reasons.append(f"ungrounded_quotes_for_chunks: {', '.join(ungrounded_quotes)}")
    if invalid_inline_ids:
        failure_reasons.append(f"invalid_inline_ids: {', '.join(invalid_inline_ids)}")
    if unlinked_inline_ids:
        failure_reasons.append(f"unlinked_inline_ids: {', '.join(unlinked_inline_ids)}")

    citation_valid = not failure_reasons
    final_status: Literal["answered", "insufficient_context", "verification_failed"] = (
        "answered" if (citation_valid or not strict) else "verification_failed"
    )

    return VerificationResult(
        final_status=final_status,
        citation_valid=citation_valid,
        citations=verified_list,
        invalid_chunk_ids=invalid_chunk_ids,
        ungrounded_quotes=ungrounded_quotes,
        invalid_inline_ids=invalid_inline_ids,
        unlinked_inline_ids=unlinked_inline_ids,
        failure_reasons=failure_reasons,
    )
