"""Deterministic heading-aware document parsing, chunking, and SHA-256 hashing."""

import hashlib
import io
import re
from dataclasses import dataclass
from typing import Literal

from pypdf import PdfReader

from app.core.exceptions import ValidationDomainError

SourceType = Literal["markdown", "text", "pdf"]

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    """Deterministic pre-embedding chunk produced from a canonical document."""

    chunk_id: str
    chunk_index: int
    heading: str
    content: str
    char_count: int
    chunk_sha256: str


@dataclass(frozen=True, slots=True)
class PreparedDocument:
    """Normalized document with SHA-256 fingerprint and deterministic chunks."""

    source_uri: str
    title: str
    source_type: SourceType
    canonical_text: str
    doc_sha256: str
    chunks: list[ChunkDraft]


def normalize_text(text: str) -> str:
    """Canonicalize line endings and whitespace for stable SHA-256 fingerprinting."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return "\n".join(lines).strip()


def sha256_hex(text: str) -> str:
    """Return lowercase SHA-256 hex digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_pdf_text(raw_bytes: bytes) -> str:
    """Extract text page-by-page from a PDF byte payload."""
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValidationDomainError(f"Failed to parse PDF document: {exc}") from exc

    pages: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(f"## Page {page_num}\n\n{extracted}")
    if not pages:
        raise ValidationDomainError("PDF document contained no extractable text.")
    return "\n\n".join(pages)


def infer_source_type(source_uri: str, explicit_type: str | None = None) -> SourceType:
    """Resolve source type from explicit input or file extension."""
    if explicit_type is not None:
        lowered = explicit_type.lower()
        if lowered in ("markdown", "md"):
            return "markdown"
        if lowered in ("text", "txt"):
            return "text"
        if lowered == "pdf":
            return "pdf"
        raise ValidationDomainError(f"Unsupported source_type: {explicit_type}")

    lower_uri = source_uri.lower()
    if lower_uri.endswith((".md", ".markdown", ".mdx")):
        return "markdown"
    if lower_uri.endswith(".pdf"):
        return "pdf"
    return "text"


def make_chunk_id(source_uri: str, chunk_index: int, chunk_sha256: str) -> str:
    """Build a readable, collision-resistant deterministic chunk ID."""
    base_name = source_uri.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
    slug = _SLUG_RE.sub("_", base_name).strip("_")[:20] or "doc"
    uri_digest = sha256_hex(source_uri)[:6]
    return f"{slug}-{uri_digest}:{chunk_index:04d}:{chunk_sha256[:8]}"


@dataclass(slots=True)
class _Section:
    heading: str
    body: str


def _split_markdown_sections(text: str, default_heading: str) -> list[_Section]:
    """Split Markdown text by ATX headings while ignoring headings inside code fences."""
    sections: list[_Section] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    active_fence: str | None = None
    current_heading = default_heading

    for line in text.split("\n"):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            fence_marker = fence_match.group(2)[0]
            if active_fence is None:
                active_fence = fence_marker
            elif active_fence == fence_marker:
                active_fence = None
            buffer.append(line)
            continue

        if active_fence is None:
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                body_text = "\n".join(buffer).strip()
                if body_text:
                    sections.append(_Section(heading=current_heading, body=body_text))
                buffer.clear()

                level = len(heading_match.group(1))
                heading_title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_title))
                current_heading = " > ".join(item[1] for item in heading_stack)
                continue

        buffer.append(line)

    tail = "\n".join(buffer).strip()
    if tail:
        sections.append(_Section(heading=current_heading, body=tail))

    return sections


def _split_into_atomic_blocks(section_body: str) -> list[str]:
    """Split section body into paragraphs while preserving fenced code blocks intact."""
    blocks: list[str] = []
    current: list[str] = []
    active_fence: str | None = None

    for line in section_body.split("\n"):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            fence_marker = fence_match.group(2)[0]
            if active_fence is None:
                active_fence = fence_marker
            elif active_fence == fence_marker:
                active_fence = None
            current.append(line)
            continue

        if active_fence is None and not line.strip():
            block = "\n".join(current).strip()
            if block:
                blocks.append(block)
            current.clear()
            continue

        current.append(line)

    trailing = "\n".join(current).strip()
    if trailing:
        blocks.append(trailing)
    return blocks


def _hard_split_oversized_block(block: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a single block exceeding chunk_size along line or word boundaries."""
    lines = block.split("\n")
    pieces: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for line in lines:
        if len(line) > chunk_size:
            if buf:
                pieces.append("\n".join(buf).strip())
                buf.clear()
                buf_len = 0
            start = 0
            while start < len(line):
                end = min(len(line), start + chunk_size)
                if end < len(line):
                    space_idx = line.rfind(" ", start + chunk_size // 2, end)
                    if space_idx > start:
                        end = space_idx
                pieces.append(line[start:end].strip())
                if end >= len(line):
                    break
                start = max(start + 1, end - chunk_overlap)
            continue

        added = len(line) + (1 if buf else 0)
        if buf and buf_len + added > chunk_size:
            pieces.append("\n".join(buf).strip())
            buf.clear()
            buf_len = 0
        buf.append(line)
        buf_len += len(line) + (1 if len(buf) > 1 else 0)

    if buf:
        pieces.append("\n".join(buf).strip())
    return [p for p in pieces if p]


def _tail_overlap(text: str, overlap: int) -> str:
    """Extract up to `overlap` trailing characters snapped to a word boundary."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    snippet = text[-overlap:]
    first_space = snippet.find(" ")
    if 0 < first_space < len(snippet) - 1:
        return snippet[first_space + 1 :].strip()
    return snippet.strip()


def _pack_section_blocks(
    blocks: list[str],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Greedily pack atomic blocks up to chunk_size with tail overlap between chunks."""
    expanded: list[str] = []
    for block in blocks:
        if len(block) <= chunk_size:
            expanded.append(block)
        else:
            expanded.extend(_hard_split_oversized_block(block, chunk_size, chunk_overlap))

    chunks: list[str] = []
    current = ""
    for block in expanded:
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            overlap_prefix = _tail_overlap(current, chunk_overlap)
            if overlap_prefix and len(overlap_prefix) + 2 + len(block) <= chunk_size:
                current = f"{overlap_prefix}\n\n{block}"
            else:
                current = block
        else:
            current = block

    if current:
        chunks.append(current)
    return chunks


def chunk_document(
    *,
    source_uri: str,
    title: str,
    raw_text: str,
    source_type: SourceType,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> PreparedDocument:
    """Produce canonical hash and deterministic heading-aware chunks for a document."""
    if chunk_overlap >= chunk_size:
        raise ValidationDomainError("chunk_overlap must be strictly less than chunk_size.")

    canonical = normalize_text(raw_text)
    if not canonical:
        raise ValidationDomainError(f"Document {source_uri!r} has no non-empty text.")

    doc_sha256 = sha256_hex(canonical)
    if source_type in ("markdown", "pdf"):
        sections = _split_markdown_sections(canonical, default_heading=title)
    else:
        sections = [_Section(heading=title, body=canonical)]

    chunks: list[ChunkDraft] = []
    chunk_index = 0
    for section in sections:
        blocks = _split_into_atomic_blocks(section.body)
        packed = _pack_section_blocks(
            blocks,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for text_piece in packed:
            piece = text_piece.strip()
            if not piece:
                continue
            c_sha = sha256_hex(f"{section.heading}\n{piece}")
            c_id = make_chunk_id(source_uri, chunk_index, c_sha)
            chunks.append(
                ChunkDraft(
                    chunk_id=c_id,
                    chunk_index=chunk_index,
                    heading=section.heading,
                    content=piece,
                    char_count=len(piece),
                    chunk_sha256=c_sha,
                )
            )
            chunk_index += 1

    return PreparedDocument(
        source_uri=source_uri,
        title=title,
        source_type=source_type,
        canonical_text=canonical,
        doc_sha256=doc_sha256,
        chunks=chunks,
    )
