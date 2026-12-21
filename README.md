# groundline

Grounded Technical Documentation RAG Gateway & Retrieval Evaluation Engine.

`groundline` is a FastAPI + PostgreSQL (`pgvector` + `tsvector`) retrieval-augmented generation gateway and retrieval evaluation harness built without framework abstractions like LangChain or LlamaIndex. Every query executes hybrid vector/lexical SQL with Reciprocal Rank Fusion (RRF), enforces pre-generation refusal thresholds, validates structured JSON citations deterministically against retrieved chunk text, and logs full telemetry for side-by-side evaluation comparisons.

## System Architecture

```
                         +-----------------------------+
                         |  React + Vite Dev Console   |
                         |  - Query/Grounding Inspector|
                         |  - Eval Runs Dashboard      |
                         +--------------+--------------+
                                        | HTTP + X-Request-ID
                                        v
+-------------------------------------------------------------------------------+
| FastAPI Gateway (app/main.py)                                                 |
| - Async lifespan (DB pool + schema bootstrap)                                 |
| - X-Request-ID ContextVar JSON logging & RFC-7807 problem+json error handlers |
+-------+-------------------------------+-------------------------------+-------+
        |                               |                               |
        v                               v                               v
+-------------------+       +-----------------------+       +-------------------+
| IngestionService  |       | HybridRetriever       |       | EvalRunner        |
| (app/ingestion)   |       | (app/retrieval)       |       | (app/eval)        |
| - Heading-aware   |       | - pgvector HNSW (<=>) |       | - golden_set.jsonl|
|   MD/TXT/PDF      |       | - tsvector GIN        |       | - Hit@K, MRR      |
| - SHA-256 doc +   |       | - SQL RRF (k=60)      |       | - Refusal Acc     |
|   chunk dedup     |       | - Threshold refusal   |       | - p50/p95 latency |
+--------+----------+       +-----------+-----------+       +---------+---------+
         |                              |                             |
         |                              v (if passes threshold)       |
         |                  +-----------------------+                 |
         |                  | Generation & Verifier |                 |
         |                  | (app/generation)      |                 |
         |                  | - google-genai SDK    |                 |
         |                  | - OpenAI-compatible   |                 |
         |                  | - Deterministic quote |                 |
         |                  |   & ID span verifier  |                 |
         |                  +-----------+-----------+                 |
         |                              |                             |
         +------------------------------+-----------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| PostgreSQL 16 + pgvector (psycopg3 AsyncConnectionPool)                       |
| - documents        (doc_sha256, chunk_size, chunk_overlap)                    |
| - document_chunks  (vector(768) HNSW, generated search_tsv GIN, chunk_sha256) |
| - query_logs       (ranks, rrf_score, citations, verification_details, usage) |
| - eval_runs / eval_case_results                                               |
+-------------------------------------------------------------------------------+
```

## SQL Hybrid Search & RRF Design

Hybrid retrieval executes inside a single parameterized SQL query (`app/retrieval/service.py`) wrapped in a short read-only transaction with `SET LOCAL statement_timeout` and `SET LOCAL hnsw.ef_search`:

1. **`vector_raw` -> `vector_candidates`**: Isolates `ORDER BY c.embedding <=> %(query_embedding)s ASC LIMIT %(candidate_k)s` in a standalone subquery so PostgreSQL selects the HNSW index scan (`vector_cosine_ops`) before computing `ROW_NUMBER()` ranks.
2. **`lexical_raw` -> `lexical_candidates`**: Uses a `GENERATED ALWAYS AS (...) STORED` `tsvector` column (`setweight(..., 'A')` on section headings, `'B'` on body text) indexed by GIN. Queries are parsed safely with `websearch_to_tsquery('english', %(query_text)s)` and scored with `ts_rank_cd(..., 32)` (normalizing cover density into `[0, 1)`).
3. **`fused`**: Performs a `FULL OUTER JOIN` on `chunk_id` across both bounded candidate pools and computes Reciprocal Rank Fusion:

```sql
COALESCE(vector_weight / (rrf_k + v.vector_rank), 0.0)
+ COALESCE(lexical_weight / (rrf_k + l.lexical_rank), 0.0)
```

With default `rrf_k = 60` and equal weights (`1.0`), a rank-1 hit in one retriever scores `1 / 61 = 0.01639`, while a chunk ranking #1 in both scores `2 / 61 = 0.03279`.

## Key Engineering Tradeoffs

- **PostgreSQL (`pgvector` + `tsvector`) over external vector databases**: Keeping vectors, full-text tokens, document SHA-256 metadata, `query_logs`, and `eval_runs` in one ACID database eliminates cross-system synchronization drift, supports atomic document replacement (`INSERT ... ON CONFLICT` + `DELETE` + `INSERT`), and executes hybrid fusion in one round trip.
- **768-dimensional Matryoshka embeddings (`<= 2,000` HNSW cap)**: `pgvector` enforces a 2,000-dimension limit on HNSW indexes over `vector(N)` columns. Configuring `output_dimensionality=768` (configurable up to `2000` via `GROUNDLINE_EMBEDDING_DIMENSIONS`) keeps HNSW graphs compact while remaining compatible with both `gemini-embedding-001` and OpenAI `text-embedding-3-small`.
- **No database connection held across external API calls**: `IngestionService` and `QueryService` borrow pooled connections only for short SQL reads/writes and release them before calling embedding or LLM APIs, preventing `PoolTimeout` exhaustion under upstream latency spikes.
- **Pre-generation threshold refusal + deterministic verification**: Out-of-domain queries (like `eval/golden_set.jsonl` negative cases) short-circuit before calling the LLM whenever `max_rrf_score < min_rrf_score` or when weak vector similarity lacks a strong lexical override (`min_lexical_override_score`). Responses that reach the LLM must pass deterministic ID membership, inline `[chunk_id]` linkage, and quote containment/ordered-token checks in `app/generation/verifier.py`.
- **Provider abstraction without SDK lock-in**: Default generation uses the official `google-genai` SDK (`client.aio.interactions.create` + `client.aio.models.embed_content`) with structured JSON `response_format`; switching `GROUNDLINE_LLM_PROVIDER=openai_compatible` and `GROUNDLINE_EMBEDDING_PROVIDER=openai_compatible` targets OpenAI, vLLM, or Ollama endpoints via `httpx`.

## Failure Modes & Mitigations

- **Upstream rate limits or stalls**: `app/core/retry.py` wraps all provider requests in per-attempt `asyncio.wait_for` timeouts and jittered exponential backoff on HTTP `408/429/5xx` and transport errors, surfacing HTTP `502` or `504` RFC-7807 `application/problem+json` errors.
- **Pool saturation / DB outage**: `acquire_connection` maps `PoolTimeout` and `OperationalError` to HTTP `503` with `Retry-After: 2`.
- **Single-keyword lexical false positives**: If an out-of-domain query shares a generic stemmed word (`configure`, `default`) with a doc chunk, `vector_similarity` stays low while `lexical_rank=1` yields `rrf=0.01639`. Requiring `max_lexical_score >= min_lexical_override_score` (default `0.25`) when `max_vector_similarity < min_vector_similarity` blocks false positives while preserving exact error-code/symbol matches.
- **Code brackets in technical answers**: Answers containing `Annotated[int, Depends(...)]` or `` `arr[0]` `` could look like citation markers. `extract_inline_chunk_ids` strips fenced and inline code spans and requires citation-like boundaries before flagging unknown IDs.

## Quickstart

### 1. Start PostgreSQL (`pgvector:pg16`) and Full-Stack App via Docker Compose

```bash
cp .env.example .env
# Add GEMINI_API_KEY (or set GROUNDLINE_LLM_PROVIDER=openai_compatible + GROUNDLINE_OPENAI_API_KEY)
docker compose up --build -d
curl http://localhost:8000/health
```

The multi-stage [Dockerfile](Dockerfile) compiles `frontend/dist` and serves both the FastAPI API and the React Developer Console from `http://localhost:8000`.

## Deployment

### Single-Container Full Stack (Recommended)

Because [Dockerfile](Dockerfile) builds the Vite frontend into `/app/frontend/dist` and FastAPI serves static SPA routes when `GROUNDLINE_SERVE_FRONTEND=true` (while preserving `404 application/problem+json` on unknown `/api/*` paths), one container hosts both the UI and API with zero CORS friction and respects `$PORT`:

- **Render Blueprint:** Connect `https://github.com/satyam160/groundline` in Render and deploy via [render.yaml](render.yaml) (provisions PostgreSQL 16 + web service; supply `GEMINI_API_KEY` in the dashboard).
- **Railway:** Deploy directly from GitHub using [railway.toml](railway.toml), attach a PostgreSQL service with `pgvector` enabled (or Neon/Supabase), and set `GROUNDLINE_DATABASE_URL` and `GEMINI_API_KEY`.
- **Fly.io:** Run `fly launch --no-deploy` with [fly.toml](fly.toml), attach a `pgvector`-enabled Postgres URL via `fly secrets set GROUNDLINE_DATABASE_URL=... GEMINI_API_KEY=...`, then `fly deploy`.
- **Cloud Run + Neon / Supabase:** Build and push [Dockerfile](Dockerfile), passing `GROUNDLINE_DATABASE_URL` (pointing to a `pgvector`-enabled Postgres instance) and `GEMINI_API_KEY`.

### Split Frontend + Backend (Optional)

If you host `frontend/` separately (for example on Vercel using [frontend/vercel.json](frontend/vercel.json), Netlify, or Cloudflare Pages):

1. Set `VITE_API_BASE_URL=https://your-api-domain.example.com` in the frontend build environment (see [frontend/.env.example](frontend/.env.example)).
2. Add your frontend origin to `GROUNDLINE_CORS_ORIGINS` on the backend service (for example `'["https://groundline.vercel.app"]'`).

### 2. Local Development Setup

Backend:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn app.main:app --reload --port 8000
```

Frontend Developer Console (in a second terminal):

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` (proxied to `http://localhost:8000`).

### 3. Ingest Sample Docs and Run Evaluations

Ingest `data/sample_docs/` via API:

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "data/sample_docs"}'
```

Run the 24-case golden evaluation benchmark (`18` technical docs questions + `6` out-of-domain negative refusal queries) via CLI:

```bash
python -m eval.run_eval --run-name baseline-v1 --ingest-dir data/sample_docs --prompt-version v1 --top-k 5
python -m eval.run_eval --run-name strict-v2 --prompt-version v2 --top-k 5 --compare-to 1
```

Or trigger/compare evaluations directly via `POST /api/v1/evals/run`, `GET /api/v1/evals/compare`, or the **Evaluation Runs Dashboard** tab in the console.

## Testing & Verification

```bash
# Lint & strict typecheck
ruff check app eval tests
mypy app eval tests

# Unit & API boundary suite (mocked DB/LLM)
pytest

# Live PostgreSQL + pgvector integration suite
GROUNDLINE_TEST_DATABASE_URL="postgresql://groundline:groundline@localhost:5432/groundline" \
  pytest -m integration

# Frontend typecheck & production bundle
cd frontend && npm run build
```
