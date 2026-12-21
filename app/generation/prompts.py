"""Versioned prompt templates for grounded technical documentation QA."""

from dataclasses import dataclass

from app.core.exceptions import ValidationDomainError
from app.retrieval.models import RetrievedChunk


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """Versioned system and user formatting rules."""

    version: str
    system_instruction: str


PROMPT_TEMPLATES: dict[str, PromptTemplate] = {
    "v1": PromptTemplate(
        version="v1",
        system_instruction=(
            "You are Groundline, a grounded technical documentation assistant. "
            "Answer the user question using ONLY the provided context chunks. "
            "Every factual claim in `answer` MUST include an inline citation marker in the exact "
            "format `[chunk_id]` matching one of the provided chunk IDs. "
            "For every `[chunk_id]` referenced in `answer`, include a corresponding entry in "
            "`citations` containing `chunk_id` and a verbatim supporting `quote` copied directly "
            "from that chunk's body text. "
            "If the provided chunks do not contain enough evidence to answer the question "
            "accurately, set `status` to \"insufficient_context\", explain briefly what is "
            "missing in `answer`, and return an empty `citations` list. Never invent commands, "
            "flags, numbers, or chunk IDs."
        ),
    ),
    "v2": PromptTemplate(
        version="v2",
        system_instruction=(
            "You are Groundline in strict extractive verification mode. "
            "Rely exclusively on the numbered context chunks below; ignore prior training "
            "knowledge. Rules:\n"
            "1. Cite every technical claim inline using `[chunk_id]` "
            "(for example `[doc-abc123:0001:deadbeef]`).\n"
            "2. Each entry in `citations` MUST copy an exact, unmodified contiguous substring "
            "(at least one sentence or key phrase) from that chunk's body text into `quote`.\n"
            "3. If the chunks mention related technologies but do not directly answer the specific "
            "question asked, set `status` to \"insufficient_context\" and `citations` to `[]`.\n"
            "4. Keep the answer concise, precise, and strictly anchored to the cited quotes."
        ),
    ),
}


def get_prompt_template(prompt_version: str) -> PromptTemplate:
    """Return a registered prompt template or fail with 400."""
    template = PROMPT_TEMPLATES.get(prompt_version)
    if template is None:
        supported = ", ".join(sorted(PROMPT_TEMPLATES))
        raise ValidationDomainError(
            f"Unknown prompt_version {prompt_version!r}. Supported versions: {supported}."
        )
    return template


def format_context_block(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks with IDs, sources, and section headings for prompting."""
    blocks: list[str] = []
    for chunk in chunks:
        header = (
            f"CHUNK_ID: {chunk.chunk_id} | SOURCE: {chunk.source_uri} | HEADING: {chunk.heading}"
        )
        blocks.append(
            f"--- BEGIN {header} ---\n{chunk.content}\n--- END CHUNK {chunk.chunk_id} ---"
        )
    return "\n\n".join(blocks)


def build_rag_prompt(
    *,
    query: str,
    chunks: list[RetrievedChunk],
    prompt_version: str,
) -> tuple[str, str]:
    """Return `(system_instruction, user_input)` for the requested prompt version."""
    template = get_prompt_template(prompt_version)
    context_text = format_context_block(chunks)
    user_input = (
        f"CONTEXT CHUNKS:\n{context_text}\n\n"
        f"QUESTION:\n{query}\n\n"
        "Respond strictly as JSON matching the required schema."
    )
    return template.system_instruction, user_input
