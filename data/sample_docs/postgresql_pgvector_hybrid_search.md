# PostgreSQL and pgvector Hybrid Search Reference

This reference covers vector indexing, full-text search with `tsvector`, and Reciprocal Rank Fusion (RRF) inside PostgreSQL 16 with the `pgvector` extension.

## Vector Storage and Dimension Constraints

The `pgvector` extension adds the `vector(N)` column type for single-precision (`float32`) embeddings and `halfvec(N)` for half-precision (`float16`) embeddings.

- Standard `vector` columns support up to **2,000 dimensions** for `hnsw` and `ivfflat` indexes.
- `halfvec` columns support up to **4,000 dimensions** for `hnsw` indexes, halving memory footprint on disk and in shared buffers.
- When using embedding models whose default output exceeds 2,000 dimensions (such as 3,072-dimensional Matryoshka models), set `output_dimensionality` to `768` or `1536` before indexing `vector(N)` with HNSW.
- Normalize vectors to unit L2 length when using inner-product (`<#>`) so inner product equals cosine similarity; otherwise prefer the cosine distance operator `<=>`, where `cosine_similarity = 1 - (embedding <=> query_vector)`.

## HNSW vs IVFFlat Index Tradeoffs

`pgvector` provides two approximate nearest neighbor (ANN) index types: `hnsw` and `ivfflat`.

### HNSW Index Configuration

Hierarchical Navigable Small World (HNSW) builds a multi-layer proximity graph on insert and requires no training step.

```sql
CREATE INDEX idx_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
```

- `m` (default `16`): maximum bidirectional links per node per layer. Higher values improve recall on high-dimensional spaces at the cost of memory and build time.
- `ef_construction` (default `64`): size of the dynamic candidate list during index construction. Must be at least `2 * m`.
- `hnsw.ef_search` (session/transaction runtime parameter, default `40`): size of the candidate list during query traversal. Increasing `SET LOCAL hnsw.ef_search = 100` improves recall at higher query latency.
- `hnsw.iterative_scan`: available in `pgvector >= 0.8.0` (`relaxed_order` or `strict_order`) to prevent under-filled results when selective `WHERE` filters prune graph candidates.

### IVFFlat Index Tradeoffs

IVFFlat partitions vectors into `lists` Voronoi cells using k-means clustering.

- IVFFlat builds faster and uses less memory than HNSW, but requires existing representative rows before `CREATE INDEX` and suffers recall degradation if table distribution shifts without rebuilding.
- Query-time recall depends on `ivfflat.probes` (default `1`), typically set near `sqrt(lists)`.
- For production RAG workloads with incremental document ingestion, HNSW is preferred because recall remains stable as chunks are added or updated.

## Native Full-Text Search with tsvector and GIN

PostgreSQL provides built-in lexical search via `tsvector` documents and `tsquery` expressions without external search engines.

```sql
ALTER TABLE document_chunks
    ADD COLUMN search_tsv tsvector
    GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(heading, '')), 'A') ||
        setweight(to_tsvector('english', content), 'B')
    ) STORED;

CREATE INDEX idx_chunks_search_tsv_gin
    ON document_chunks
    USING gin (search_tsv);
```

- Assigning weight `'A'` to section headings and `'B'` to body text boosts exact title and symbol matches over incidental body mentions.
- `websearch_to_tsquery('english', query)` safely parses arbitrary user queries, quotes, and `-exclusions` without throwing syntax errors on punctuation like colons, brackets, or slashes common in technical documentation.
- `ts_rank_cd(search_tsv, ts_query, 32)` computes cover-density ranking; normalization flag `32` maps the score into `[0, 1)` via `rank / (rank + 1)`.

## Reciprocal Rank Fusion (RRF) in SQL

Reciprocal Rank Fusion combines ranked candidate lists from disparate scoring scales (cosine similarity in `[0, 1]` and unbounded lexical `ts_rank_cd`) using rank position alone:

$$\text{RRF}(d) = \frac{w_v}{k + \text{rank}_{\text{vector}}(d)} + \frac{w_l}{k + \text{rank}_{\text{lexical}}(d)}$$

- Standard smoothing constant `k = 60` dampens dominance from rank-1 outliers while rewarding chunks that rank strongly in both semantic and lexical retrieval.
- Fetch a bounded candidate pool per retriever (`candidate_k`, typically `max(top_k * 4, 25)`) before taking a `FULL OUTER JOIN` on `chunk_id` so candidates appearing in only one branch still receive a partial score.
- Using `FULL OUTER JOIN` ensures exact identifier queries (such as error codes like `ERR_CONNECTION_RESET` or function names) survive even if vector embeddings scatter, while paraphrased conceptual queries survive even when exact keywords miss.
- Enforce a minimum retrieval threshold (`min_rrf_score` or `min_vector_similarity`) before invoking generation to block out-of-domain hallucinations.
