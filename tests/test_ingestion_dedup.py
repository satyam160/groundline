"""Tests for SHA-256 deduplication and chunk-level embedding reuse in IngestionService."""

from datetime import UTC, datetime
from typing import Any, Literal

import pytest

from app.core.config import Settings
from app.ingestion.service import DocumentInput, IngestionService


class _FakeCursor:
    def __init__(
        self,
        rows: list[dict[str, Any]] | None = None,
        one: dict[str, Any] | None = None,
    ) -> None:
        self._rows = rows or []
        self._one = one

    async def fetchone(self) -> dict[str, Any] | None:
        return self._one

    async def fetchall(self) -> list[dict[str, Any]]:
        return self._rows


class _FakeTransaction:
    async def __aenter__(self) -> "_FakeTransaction":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


class _FakeBatchCursor:
    def __init__(self, state: dict[str, Any], doc_id: int | None = None) -> None:
        self._state = state
        self._doc_id = doc_id

    async def __aenter__(self) -> "_FakeBatchCursor":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def executemany(self, query: str, params_seq: list[tuple[Any, ...]]) -> None:
        assert "INSERT INTO document_chunks" in query
        for row in params_seq:
            chunk_id, doc_id, chunk_idx, heading, content, char_cnt, c_sha, vec, meta = row
            self._state["chunks"][chunk_id] = {
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "chunk_index": chunk_idx,
                "heading": heading,
                "content": content,
                "char_count": char_cnt,
                "chunk_sha256": c_sha,
                "embedding": vec.to_list() if hasattr(vec, "to_list") else list(vec),
                "metadata": meta,
            }


class _FakeConn:
    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state

    def transaction(self) -> _FakeTransaction:
        return _FakeTransaction()

    def cursor(self) -> _FakeBatchCursor:
        return _FakeBatchCursor(self._state)

    async def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
        q = " ".join(query.split())
        if "FROM documents WHERE source_uri = %s" in q:
            doc = self._state["docs_by_uri"].get(params[0])
            return _FakeCursor(one=doc)

        if "SELECT DISTINCT ON (chunk_sha256) chunk_sha256, embedding FROM document_chunks" in q:
            wanted = set(params[0])
            found: list[dict[str, Any]] = []
            seen_hashes: set[str] = set()
            for chunk in self._state["chunks"].values():
                h = chunk["chunk_sha256"]
                if h in wanted and h not in seen_hashes:
                    seen_hashes.add(h)
                    found.append({"chunk_sha256": h, "embedding": chunk["embedding"]})
            return _FakeCursor(rows=found)

        if "INSERT INTO documents" in q:
            source_uri, title, s_type, doc_sha, c_size, c_overlap, c_cnt, _meta = params
            existing = self._state["docs_by_uri"].get(source_uri)
            if existing is None:
                doc_id = self._state["next_doc_id"]
                self._state["next_doc_id"] += 1
            else:
                doc_id = existing["id"]
            record = {
                "id": doc_id,
                "source_uri": source_uri,
                "title": title,
                "source_type": s_type,
                "doc_sha256": doc_sha,
                "chunk_size": c_size,
                "chunk_overlap": c_overlap,
                "chunk_count": c_cnt,
                "updated_at": datetime.now(UTC),
            }
            self._state["docs_by_uri"][source_uri] = record
            return _FakeCursor(one={"id": doc_id})

        if "DELETE FROM document_chunks WHERE document_id = %s" in q:
            doc_id = params[0]
            to_remove = [
                cid for cid, c in self._state["chunks"].items() if c["document_id"] == doc_id
            ]
            for cid in to_remove:
                del self._state["chunks"][cid]
            return _FakeCursor()

        raise AssertionError(f"Unexpected SQL in test fake: {q}")


class _FakePool:
    def __init__(self) -> None:
        self.state: dict[str, Any] = {
            "next_doc_id": 1,
            "docs_by_uri": {},
            "chunks": {},
        }

    def connection(self, timeout: float = 10.0) -> Any:
        del timeout
        state = self.state

        class _Ctx:
            async def __aenter__(self) -> _FakeConn:
                return _FakeConn(state)

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                return None

        return _Ctx()


class _CountingEmbedder:
    model_name = "fake-embed"
    dimensions = 64

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"],
    ) -> list[list[float]]:
        del task_type
        self.calls.append(list(texts))
        return [[0.1] * self.dimensions for _ in texts]


@pytest.mark.asyncio
async def test_idempotent_sha256_skips_unchanged_and_reuses_unchanged_chunks() -> None:
    pool: Any = _FakePool()
    embedder = _CountingEmbedder()
    settings = Settings(embedding_dimensions=64, chunk_size=300, chunk_overlap=40)
    service = IngestionService(pool, embedder, settings)

    doc_v1 = DocumentInput(
        source_uri="docs/sample.md",
        title="Sample",
        raw_text="# Section A\n\nAlpha stable paragraph.\n\n# Section B\n\nOriginal beta text.",
        source_type="markdown",
        metadata={},
    )

    first = await service.ingest_documents([doc_v1])
    assert first[0].status == "ingested"
    assert first[0].total_chunks == 2
    assert first[0].embedded_chunks == 2
    assert first[0].reused_chunks == 0
    assert len(embedder.calls) == 1

    # Re-ingest exact same document -> must skip completely with zero embedding API calls.
    second = await service.ingest_documents([doc_v1])
    assert second[0].status == "skipped"
    assert second[0].embedded_chunks == 0
    assert second[0].reused_chunks == 2
    assert len(embedder.calls) == 1

    # Modify only Section B -> Section A's chunk_sha256 embedding must be reused!
    doc_v2 = DocumentInput(
        source_uri="docs/sample.md",
        title="Sample",
        raw_text="# Section A\n\nAlpha stable paragraph.\n\n# Section B\n\nUpdated beta content.",
        source_type="markdown",
        metadata={},
    )
    third = await service.ingest_documents([doc_v2])
    assert third[0].status == "updated"
    assert third[0].total_chunks == 2
    assert third[0].reused_chunks == 1
    assert third[0].embedded_chunks == 1
    assert len(embedder.calls) == 2
    assert len(embedder.calls[1]) == 1

    # Changing chunk_size must re-chunk instead of skipping on doc_sha256 alone.
    fourth = await service.ingest_documents([doc_v2], chunk_size=250, chunk_overlap=30)
    assert fourth[0].status == "updated"
