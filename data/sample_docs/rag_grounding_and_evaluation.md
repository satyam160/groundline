# Grounded RAG Architecture: Deduplication, Refusal, and Evaluation

This specification defines deterministic engineering controls for technical documentation RAG pipelines: content-addressable ingestion, thresholded refusal, citation span verification, and offline retrieval evaluation.

## Content-Addressable SHA-256 Ingestion

Naive document loaders re-embed entire corpora on every run, causing duplicate vector rows and unnecessary API spend.

- Normalize line endings (`\r\n` to `\n`) before computing a document-level `doc_sha256` over the extracted canonical text.
- If a document's `source_uri` already exists in the `documents` table with an identical `doc_sha256` and active chunking configuration (`chunk_size`, `chunk_overlap`), skip chunking and embedding completely (`status: "skipped"`).
- When a document changes, compute a deterministic `chunk_sha256` and deterministic `chunk_id` (for example, `f"{doc_id}:{chunk_index}:{chunk_sha256[:12]}"` or SHA-256 keyed by `source_uri` and `chunk_sha256`) for each new chunk.
- Reuse existing embeddings from prior chunks sharing the same `chunk_sha256` within the document or corpus before issuing new embedding API calls, then delete obsolete chunks for that `document_id` inside one atomic transaction.

## Heading-Aware Markdown and PDF Chunking

Fixed-character slicing breaks code fences and detaches prose from section headings.

- Parse Markdown headings (`#`, `##`, `###`) to track a hierarchical heading breadcrumb (for example, `"HNSW Index Configuration > IVFFlat Index Tradeoffs"`) and store that breadcrumb on each chunk.
- Keep fenced code blocks intact when possible, splitting only at paragraph or line boundaries up to `chunk_size` characters with `chunk_overlap` trailing context carried into the next chunk.
- Prepending or indexing the heading path separately (`heading` column weighted `'A'` in PostgreSQL `tsvector`) preserves structural context without corrupting exact quote verification against raw `content`.

## Thresholded Refusal Before Generation

Calling a generator LLM when retrieval found no relevant context wastes tokens and invites parametric hallucinations.

- Evaluate retrieval confidence immediately after the hybrid SQL query returns candidate chunks.
- Trigger short-circuit refusal (`status: "insufficient_context"`) before calling the LLM whenever:
  1. Zero chunks are returned, OR
  2. The maximum RRF score falls below `min_rrf_score` (for example, `0.012` with `k=60`, noting that a single rank-1 hit in one retriever with weight `1.0` yields `1 / 61 = 0.01639`, while dual rank-1 yields `2 / 61 = 0.03279`), AND/OR
  3. Both maximum cosine similarity falls below `min_vector_similarity` (for example, `0.45`) and maximum lexical rank is zero.
- Recording `refusal_reason` and `max_rrf_score` in `query_logs` allows engineers to calibrate thresholds directly against false-positive and false-negative eval cases.

## Deterministic Citation Verification

Structured JSON generation asks the model for `{ "answer": str, "citations": [{ "chunk_id": str, "quote": str }], "grounded": bool }`. Model self-reported `grounded` flags are untrusted until verified deterministically in Python:

1. **ID Membership Check:** Every `chunk_id` in `citations` must belong to the exact set of `chunk_id`s retrieved for that query. Unknown or fabricated IDs fail verification immediately.
2. **Non-Empty Grounding Check:** If the model produces a substantive answer (`status: "answered"`) with zero valid citations, flag or reject the response as ungrounded (`citation_status: "unverified"`).
3. **Quote Span Verification:** Normalize whitespace and case on both the cited `quote` and the target chunk's `content`. First check exact normalized substring containment; if minor punctuation or markdown formatting differs, verify high-precision token/character overlap (for example, minimum contiguous anchor or ordered token overlap >= `0.85` for quotes of at least 4 tokens).
4. **Inline Citation Consistency:** Extract inline `[chunk_id]` markers in `answer` and confirm every inline reference appears in the verified `citations` list.

If citation verification fails in strict mode, downgrade the response to `status: "verification_failed"` (or grounded refusal) and expose exact mismatch diagnostics (`invalid_chunk_ids`, `ungrounded_quotes`) to the observability UI.

## Offline Retrieval and End-to-End Evaluation Metrics

An evaluation harness executes a versioned `golden_set.jsonl` against a specific retrieval + prompt configuration (`top_k`, `rrf_k`, `vector_weight`, `lexical_weight`, `min_rrf_score`, `min_vector_similarity`, `prompt_version`).

- **Hit@K:** fraction of answerable queries where at least one expected document or gold chunk appears in the top `K` retrieved chunks.
- **Mean Reciprocal Rank (MRR):** mean of `1 / rank` of the first relevant retrieved chunk across answerable queries (`0` if absent in top `K`).
- **Refusal Accuracy:** fraction of unanswerable negative queries correctly refused (`insufficient_context`), plus penalizing false refusals on answerable queries when reporting overall pass rate.
- **Citation Validity:** fraction of answered queries whose returned citations pass 100% deterministic verification.
- **Latency Percentiles (`p50`, `p95`):** computed from end-to-end per-case wall-clock latencies in milliseconds, enabling direct comparison when tuning `hnsw.ef_search`, `top_k`, or model selection.
