# psycopg 3 Async Connection Pooling and Transaction Safety

This reference covers asynchronous PostgreSQL access using `psycopg` (version 3), `psycopg_pool`, and `pgvector` Python bindings.

## AsyncConnectionPool Lifecycle

`psycopg_pool.AsyncConnectionPool` manages a bounded pool of persistent PostgreSQL connections and validates connection health before dispatching queries.

```python
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

async def _configure_connection(conn) -> None:
    await register_vector_async(conn)

pool = AsyncConnectionPool(
    conninfo=database_url,
    min_size=2,
    max_size=10,
    open=False,
    configure=_configure_connection,
    kwargs={"row_factory": dict_row},
)
await pool.open(wait=True, timeout=10.0)
```

- Always pass `open=False` when constructing `AsyncConnectionPool` outside an async coroutine or during module import; opening in `lifespan` via `await pool.open(wait=True)` is required in modern `psycopg_pool` versions and prevents deprecated implicit background opening.
- The `configure` callback runs once when a physical connection is established; registering `register_vector_async` there ensures `pgvector` extension OIDs are mapped before queries run.
- Note that `CREATE EXTENSION IF NOT EXISTS vector` must execute before `register_vector_async` can resolve the `vector` type OID on a fresh database. Bootstrap extensions on an initial connection before configuring vector codecs on pooled connections, or cast parameters explicitly with `%s::vector`.

## Parameterized Queries and SQL Injection Prevention

`psycopg` 3 uses server-side or client-side parameter binding with `%s` (positional) or `%(name)s` (named) placeholders.

- Never interpolate user input, document identifiers, or filter strings via Python f-strings or string concatenation.
- Dynamic table or column identifiers (if ever required) must use `psycopg.sql.Identifier`, never `%s` value placeholders.
- Named parameters (`%(query_text)s`, `%(top_k)s`) make complex multi-CTE SQL queries such as RRF retrieval self-documenting and resilient to clause reordering.

## Transaction Boundaries and Statement Timeouts

In `psycopg` 3, connections start in transactional mode (`autocommit=False` by default).

- Wrap multi-statement writes (such as inserting a parent `documents` row followed by bulk `document_chunks` rows and deleting stale chunks) inside `async with conn.transaction():` so partial failures roll back atomically.
- For ingestion idempotency, acquire a row-level lock or use `INSERT ... ON CONFLICT (source_uri) DO UPDATE` inside the same transaction to avoid race conditions when two workers ingest the same document concurrently.
- Set per-transaction guardrails with `await conn.execute("SET LOCAL statement_timeout = '5000ms'")` inside read transactions so pathological queries cannot exhaust pool capacity.

## Connection Pool Exhaustion and Recovery

Pool exhaustion occurs when concurrent requests exceed `max_size` for longer than `timeout` (default `30.0` seconds), raising `psycopg_pool.PoolTimeout`.

- Never hold a database connection open across an external LLM or embedding HTTP call. Acquire a connection, execute SQL retrieval or persistence, release the connection back to the pool, and only then invoke external model APIs.
- Configure `max_idle` and `max_lifetime` to recycle stale TCP sockets behind cloud load balancers or NAT gateways.
- Map `psycopg_pool.PoolTimeout` to HTTP `503 Service Unavailable` with a `Retry-After` hint rather than letting unhandled `500` tracebacks reach clients.
