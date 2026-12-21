"""Unit tests for deterministic heading-aware chunking and PDF extraction."""

import pytest

from app.core.exceptions import ValidationDomainError
from app.ingestion.chunker import (
    chunk_document,
    extract_pdf_text,
    infer_source_type,
    normalize_text,
)


def _build_minimal_pdf(text: str) -> bytes:
    """Construct a valid single-page PDF byte payload containing uncompressed text."""
    stream_body = f"BT\n/F1 12 Tf\n72 720 Td\n({text}) Tj\nET\n".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_body)} >>\nstream\n".encode("ascii")
            + stream_body
            + b"endstream\nendobj\n"
        ),
    ]

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    buf.extend(trailer.encode("ascii"))
    return bytes(buf)


def test_chunk_determinism_and_line_ending_normalization() -> None:
    md_lf = (
        "# Main Guide\n\n"
        "Intro paragraph explaining architecture.\n\n"
        "## HNSW Setup\n\n"
        "Use `m = 16` and `ef_construction = 64` for balanced recall.\n"
    )
    md_crlf = md_lf.replace("\n", "\r\n") + "   \r\n"

    doc_a = chunk_document(
        source_uri="docs/guide.md",
        title="Main Guide",
        raw_text=md_lf,
        source_type="markdown",
        chunk_size=500,
        chunk_overlap=50,
    )
    doc_b = chunk_document(
        source_uri="docs/guide.md",
        title="Main Guide",
        raw_text=md_crlf,
        source_type="markdown",
        chunk_size=500,
        chunk_overlap=50,
    )

    assert doc_a.doc_sha256 == doc_b.doc_sha256
    assert [c.chunk_id for c in doc_a.chunks] == [c.chunk_id for c in doc_b.chunks]
    assert [c.chunk_sha256 for c in doc_a.chunks] == [c.chunk_sha256 for c in doc_b.chunks]
    assert doc_a.chunks[0].heading == "Main Guide"
    assert doc_a.chunks[1].heading == "Main Guide > HNSW Setup"


def test_code_fence_ignores_hash_comments_as_headings() -> None:
    md = (
        "# API Setup\n\n"
        "```bash\n"
        "# This is a shell comment, not a heading\n"
        "export GROUNDLINE_TOP_K=5\n"
        "```\n\n"
        "## Next Section\n\n"
        "Follow-up paragraph.\n"
    )
    prepared = chunk_document(
        source_uri="docs/api.md",
        title="API Setup",
        raw_text=md,
        source_type="markdown",
        chunk_size=800,
        chunk_overlap=100,
    )
    assert len(prepared.chunks) == 2
    assert prepared.chunks[0].heading == "API Setup"
    assert "# This is a shell comment, not a heading" in prepared.chunks[0].content
    assert prepared.chunks[1].heading == "API Setup > Next Section"


def test_chunk_overlap_and_size_bounds() -> None:
    paragraphs = [f"Paragraph {i}: " + ("token " * 35).strip() for i in range(6)]
    raw_text = "# Long Doc\n\n" + "\n\n".join(paragraphs)

    prepared = chunk_document(
        source_uri="docs/long.md",
        title="Long Doc",
        raw_text=raw_text,
        source_type="markdown",
        chunk_size=350,
        chunk_overlap=60,
    )
    assert len(prepared.chunks) >= 3
    for chunk in prepared.chunks:
        assert chunk.char_count <= 350
        assert chunk.chunk_id.startswith("long-")


def test_pdf_extraction_and_source_type_inference() -> None:
    pdf_bytes = _build_minimal_pdf("Groundline PDF extraction test")
    extracted = extract_pdf_text(pdf_bytes)
    assert "Groundline PDF extraction test" in extracted
    assert "## Page 1" in extracted

    assert infer_source_type("notes/spec.md") == "markdown"
    assert infer_source_type("notes/manual.pdf") == "pdf"
    assert infer_source_type("notes/plain.txt") == "text"
    assert normalize_text("a  \r\nb\t\n") == "a\nb"


def test_invalid_chunk_overlap_rejected() -> None:
    with pytest.raises(ValidationDomainError):
        chunk_document(
            source_uri="docs/a.md",
            title="A",
            raw_text="hello",
            source_type="markdown",
            chunk_size=200,
            chunk_overlap=200,
        )
