"""Idempotent SHA-256 ingestion service with chunk-level embedding reuse."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pgvector import Vector

from app.core.config import Settings
from app.core.exceptions import ValidationDomainError
from app.db.pool import AsyncDictPool, acquire_connection
from app.generation.base import EmbeddingProvider
from app.ingestion.chunker import (
    PreparedDocument,
    SourceType,
    chunk_document,
    extract_pdf_text,
    infer_source_type,
    normalize_text,
    sha256_hex,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DocumentInput:
    """Normalized document payload ready for SHA-256 deduplication and chunking."""

    source_uri: str
    title: str
    raw_text: str
    source_type: SourceType
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class IngestDocumentResult:
    """Per-document ingestion telemetry summary."""

    document_id: int
    source_uri: str
    title: str
    status: Literal["ingested", "updated", "skipped"]
    doc_sha256: str
    total_chunks: int
    embedded_chunks: int
    reused_chunks: int


@dataclass(frozen=True, slots=True)
class DocumentSummary:
    """Persisted document metadata returned by GET /api/v1/documents."""

    id: int
    source_uri: str
    title: str
    source_type: str
    doc_sha256: str
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    updated_at: str


def load_directory_documents(directory: Path, *, workspace_root: Path) -> list[DocumentInput]:
    """Load supported .md/.txt/.pdf files from a workspace-contained directory."""
    resolved_root = workspace_root.resolve()
    target = resolved_root / directory if not directory.is_absolute() else directory
    resolved_dir = target.resolve()

    if not resolved_dir.is_relative_to(resolved_root):
        raise ValidationDomainError(
            f"Directory path {directory} must reside inside workspace root."
        )
    if not resolved_dir.exists() or not resolved_dir.is_dir():
        raise ValidationDomainError(f"Directory does not exist: {directory}")

    loaded: list[DocumentInput] = []
    for file_path in sorted(resolved_dir.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in {".md", ".markdown", ".txt", ".pdf"}:
            continue
        rel_uri = str(file_path.relative_to(resolved_root))
        loaded.append(load_file_bytes(source_uri=rel_uri, data=file_path.read_bytes()))

    if not loaded:
        raise ValidationDomainError(f"No .md, .txt, or .pdf files found under {directory}.")
    return loaded


def load_file_bytes(
    *,
    source_uri: str,
    data: bytes,
    title: str | None = None,
    source_type: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> DocumentInput:
    """Decode raw bytes into a DocumentInput based on file extension or explicit type."""
    resolved_type = infer_source_type(source_uri, source_type)
    if resolved_type == "pdf":
        raw_text = extract_pdf_text(data)
    else:
        try:
            raw_text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationDomainError(
                f"File {source_uri!r} is not valid UTF-8 text."
            ) from exc

    resolved_title = title or _derive_title(source_uri, raw_text, resolved_type)
    return DocumentInput(
        source_uri=source_uri,
        title=resolved_title,
        raw_text=raw_text,
        source_type=resolved_type,
        metadata=metadata or {},
    )


def _derive_title(source_uri: str, raw_text: str, source_type: SourceType) -> str:
    if source_type == "markdown":
        for line in raw_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                return stripped[2:].strip()
    return source_uri.rsplit("/", 1)[-1]


class IngestionService:
    """Coordinates idempotent SHA-256 document ingestion and embedding batching."""

    def __init__(
        self,
        pool: AsyncDictPool,
        embedding_provider: EmbeddingProvider,
        settings: Settings,
    ) -> None:
        self._pool = pool
        self._embedder = embedding_provider
        self._settings = settings

    async def ingest_documents(
        self,
        documents: list[DocumentInput],
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> list[IngestDocumentResult]:
        """Ingest documents idempotently, skipping unchanged documents and reusing chunk vectors."""
        c_size = chunk_size if chunk_size is not None else self._settings.chunk_size
        c_overlap = chunk_overlap if chunk_overlap is not None else self._settings.chunk_overlap
        if c_overlap >= c_size:
            raise ValidationDomainError("chunk_overlap must be strictly less than chunk_size.")

        results: list[IngestDocumentResult] = []
        for doc in documents:
            results.append(
                await self._ingest_single(doc, chunk_size=c_size, chunk_overlap=c_overlap)
            )
        return results

    async def list_documents(self) -> list[DocumentSummary]:
        """Return all ingested documents ordered by most recently updated."""
        async with acquire_connection(self._pool) as conn:
            cur = await conn.execute(
                """
                SELECT id, source_uri, title, source_type, doc_sha256,
                       chunk_size, chunk_overlap, chunk_count, updated_at
                FROM documents
                ORDER BY updated_at DESC, id ASC;
                """
            )
            rows = await cur.fetchall()
        return [
            DocumentSummary(
                id=int(row["id"]),
                source_uri=str(row["source_uri"]),
                title=str(row["title"]),
                source_type=str(row["source_type"]),
                doc_sha256=str(row["doc_sha256"]),
                chunk_size=int(row["chunk_size"]),
                chunk_overlap=int(row["chunk_overlap"]),
                chunk_count=int(row["chunk_count"]),
                updated_at=row["updated_at"].isoformat(),
            )
            for row in rows
        ]

    async def _ingest_single(
        self,
        doc: DocumentInput,
        *,
        chunk_size: int,
        chunk_overlap: int,
    ) -> IngestDocumentResult:
        canonical = normalize_text(doc.raw_text)
        if not canonical:
            raise ValidationDomainError(f"Document {doc.source_uri!r} has no non-empty text.")
        doc_sha = sha256_hex(canonical)

        existing_doc = await self._fetch_existing_document(doc.source_uri)
        if (
            existing_doc is not None
            and str(existing_doc["doc_sha256"]) == doc_sha
            and int(existing_doc["chunk_size"]) == chunk_size
            and int(existing_doc["chunk_overlap"]) == chunk_overlap
        ):
            chunk_count = int(existing_doc["chunk_count"])
            logger.info(
                "Skipping unchanged document",
                extra={"source_uri": doc.source_uri, "doc_sha256": doc_sha},
            )
            return IngestDocumentResult(
                document_id=int(existing_doc["id"]),
                source_uri=doc.source_uri,
                title=str(existing_doc["title"]),
                status="skipped",
                doc_sha256=doc_sha,
                total_chunks=chunk_count,
                embedded_chunks=0,
                reused_chunks=chunk_count,
            )

        prepared = chunk_document(
            source_uri=doc.source_uri,
            title=doc.title,
            raw_text=canonical,
            source_type=doc.source_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        reused_map = await self._fetch_existing_chunk_embeddings(
            list(dict.fromkeys(c.chunk_sha256 for c in prepared.chunks))
        )

        # Compute embeddings for net-new chunks outside any DB transaction so pool slots stay free.
        missing_chunks = [c for c in prepared.chunks if c.chunk_sha256 not in reused_map]
        new_embeddings: dict[str, list[float]] = {}
        if missing_chunks:
            # Deduplicate identical chunk texts inside the same batch before calling embedding API.
            unique_missing: dict[str, str] = {}
            for chunk in missing_chunks:
                unique_missing.setdefault(chunk.chunk_sha256, f"{chunk.heading}\n\n{chunk.content}")
            hashes = list(unique_missing.keys())
            texts = list(unique_missing.values())
            vectors = await self._embedder.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
            for c_hash, vec in zip(hashes, vectors, strict=True):
                new_embeddings[c_hash] = vec

        document_id = await self._persist_document_and_chunks(
            doc=doc,
            prepared=prepared,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            reused_map=reused_map,
            new_embeddings=new_embeddings,
        )

        status: Literal["ingested", "updated"] = (
            "updated" if existing_doc is not None else "ingested"
        )
        reused_count = len(prepared.chunks) - len(missing_chunks)
        logger.info(
            "Document persisted",
            extra={
                "source_uri": doc.source_uri,
                "status": status,
                "total_chunks": len(prepared.chunks),
                "embedded_chunks": len(missing_chunks),
                "reused_chunks": reused_count,
            },
        )
        return IngestDocumentResult(
            document_id=document_id,
            source_uri=doc.source_uri,
            title=doc.title,
            status=status,
            doc_sha256=prepared.doc_sha256,
            total_chunks=len(prepared.chunks),
            embedded_chunks=len(missing_chunks),
            reused_chunks=reused_count,
        )

    async def _fetch_existing_document(self, source_uri: str) -> dict[str, Any] | None:
        async with acquire_connection(self._pool) as conn:
            cur = await conn.execute(
                """
                SELECT id, title, doc_sha256, chunk_size, chunk_overlap, chunk_count
                FROM documents
                WHERE source_uri = %s;
                """,
                (source_uri,),
            )
            return await cur.fetchone()

    async def _fetch_existing_chunk_embeddings(
        self, chunk_hashes: list[str]
    ) -> dict[str, list[float]]:
        if not chunk_hashes:
            return {}
        async with acquire_connection(self._pool) as conn:
            cur = await conn.execute(
                """
                SELECT DISTINCT ON (chunk_sha256) chunk_sha256, embedding
                FROM document_chunks
                WHERE chunk_sha256 = ANY(%s);
                """,
                (chunk_hashes,),
            )
            rows = await cur.fetchall()

        result: dict[str, list[float]] = {}
        for row in rows:
            raw_vec = row["embedding"]
            if hasattr(raw_vec, "to_list"):
                result[str(row["chunk_sha256"])] = [float(x) for x in raw_vec.to_list()]
            else:
                result[str(row["chunk_sha256"])] = [float(x) for x in raw_vec]
        return result

    async def _persist_document_and_chunks(
        self,
        *,
        doc: DocumentInput,
        prepared: PreparedDocument,
        chunk_size: int,
        chunk_overlap: int,
        reused_map: dict[str, list[float]],
        new_embeddings: dict[str, list[float]],
    ) -> int:
        metadata_json = json.dumps(doc.metadata)
        async with acquire_connection(self._pool) as conn, conn.transaction():
            cur = await conn.execute(
                """
                INSERT INTO documents (
                    source_uri, title, source_type, doc_sha256,
                    chunk_size, chunk_overlap, chunk_count, metadata, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, NOW())
                ON CONFLICT (source_uri) DO UPDATE SET
                    title = EXCLUDED.title,
                    source_type = EXCLUDED.source_type,
                    doc_sha256 = EXCLUDED.doc_sha256,
                    chunk_size = EXCLUDED.chunk_size,
                    chunk_overlap = EXCLUDED.chunk_overlap,
                    chunk_count = EXCLUDED.chunk_count,
                    metadata = EXCLUDED.metadata,
                    updated_at = NOW()
                RETURNING id;
                """,
                (
                    prepared.source_uri,
                    prepared.title,
                    prepared.source_type,
                    prepared.doc_sha256,
                    chunk_size,
                    chunk_overlap,
                    len(prepared.chunks),
                    metadata_json,
                ),
            )
            row = await cur.fetchone()
            assert row is not None
            document_id = int(row["id"])

            await conn.execute(
                "DELETE FROM document_chunks WHERE document_id = %s;",
                (document_id,),
            )

            insert_rows = []
            for chunk in prepared.chunks:
                vec = (
                    reused_map[chunk.chunk_sha256]
                    if chunk.chunk_sha256 in reused_map
                    else new_embeddings[chunk.chunk_sha256]
                )
                insert_rows.append(
                    (
                        chunk.chunk_id,
                        document_id,
                        chunk.chunk_index,
                        chunk.heading,
                        chunk.content,
                        chunk.char_count,
                        chunk.chunk_sha256,
                        Vector(vec),
                        metadata_json,
                    )
                )

            async with conn.cursor() as batch_cur:
                await batch_cur.executemany(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, document_id, chunk_index, heading,
                        content, char_count, chunk_sha256, embedding, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb);
                    """,
                    insert_rows,
                )
        return document_id
