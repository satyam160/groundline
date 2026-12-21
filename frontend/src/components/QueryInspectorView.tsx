import { useEffect, useMemo, useRef, useState } from "react";
import { api, ApiProblemError } from "../api";
import type {
  QueryLogSummary,
  QueryResult,
  RetrievedChunk,
  VerifiedCitation,
} from "../types";
import { StatusBadge, statusTone } from "./StatusBadge";

const PRESET_QUERIES = [
  {
    label: "pgvector HNSW dim limit",
    query:
      "What is the maximum vector dimension supported by pgvector HNSW indexes on standard vector columns versus halfvec columns?",
  },
  {
    label: "RRF SQL formula",
    query:
      "What is the Reciprocal Rank Fusion formula and why use FULL OUTER JOIN on bounded candidate pools?",
  },
  {
    label: "psycopg3 open=False",
    query:
      "Why should AsyncConnectionPool be initialized with open=False and opened inside FastAPI lifespan?",
  },
  {
    label: "Negative (Refusal test)",
    query:
      "How do you configure Redis Cluster slot hash tags and eviction policy in Kubernetes StatefulSets?",
  },
];

function AnswerWithClickableCitations({
  answer,
  retrievedIds,
  verifiedMap,
  selectedChunkId,
  onSelectChunk,
}: {
  answer: string;
  retrievedIds: Set<string>;
  verifiedMap: Map<string, VerifiedCitation>;
  selectedChunkId: string | null;
  onSelectChunk: (chunkId: string) => void;
}) {
  const parts = useMemo(() => {
    const tokens: Array<{ type: "text"; value: string } | { type: "cite"; id: string }> = [];
    const regex = /\[([A-Za-z0-9_:-]+)\]/g;
    let lastIdx = 0;
    let match: RegExpExecArray | null;

    while ((match = regex.exec(answer)) !== null) {
      const candidateId = match[1];
      const looksLikeCitation =
        retrievedIds.has(candidateId) ||
        verifiedMap.has(candidateId) ||
        candidateId.includes(":") ||
        candidateId.startsWith("chunk") ||
        candidateId.startsWith("doc");

      if (!looksLikeCitation) continue;

      if (match.index > lastIdx) {
        tokens.push({ type: "text", value: answer.slice(lastIdx, match.index) });
      }
      tokens.push({ type: "cite", id: candidateId });
      lastIdx = match.index + match[0].length;
    }

    if (lastIdx < answer.length) {
      tokens.push({ type: "text", value: answer.slice(lastIdx) });
    }
    return tokens;
  }, [answer, retrievedIds, verifiedMap]);

  return (
    <div className="whitespace-pre-wrap text-sm leading-6 text-zinc-900">
      {parts.map((part, idx) => {
        if (part.type === "text") {
          return <span key={idx}>{part.value}</span>;
        }
        const citation = verifiedMap.get(part.id);
        const inRetrieved = retrievedIds.has(part.id);
        const isSelected = selectedChunkId === part.id;
        const tone =
          citation?.verified && inRetrieved
            ? "border-emerald-300 bg-emerald-50 text-emerald-900 hover:bg-emerald-100"
            : "border-rose-300 bg-rose-50 text-rose-900 hover:bg-rose-100";

        return (
          <button
            key={`${part.id}-${idx}`}
            type="button"
            onClick={() => onSelectChunk(part.id)}
            className={`mx-0.5 inline-flex items-center rounded border px-1.5 py-0.5 font-mono text-[11px] font-medium transition ${tone} ${
              isSelected ? "ring-2 ring-zinc-900 ring-offset-1" : ""
            }`}
            title={
              citation?.verified
                ? `Verified chunk ${part.id} (click to inspect)`
                : `Unverified citation ${part.id}`
            }
          >
            [{part.id}]
          </button>
        );
      })}
    </div>
  );
}

function HighlightedChunkText({
  content,
  quotes,
}: {
  content: string;
  quotes: string[];
}) {
  if (quotes.length === 0) {
    return (
      <pre className="whitespace-pre-wrap font-mono text-xs leading-5 text-zinc-700">
        {content}
      </pre>
    );
  }

  const lowerContent = content.toLowerCase();
  const validSpans: Array<{ start: number; end: number }> = [];
  for (const quote of quotes) {
    const trimmed = quote.trim();
    if (trimmed.length < 6) continue;
    const idx = lowerContent.indexOf(trimmed.toLowerCase());
    if (idx !== -1) {
      validSpans.push({ start: idx, end: idx + trimmed.length });
    }
  }

  if (validSpans.length === 0) {
    return (
      <pre className="whitespace-pre-wrap font-mono text-xs leading-5 text-zinc-700">
        {content}
      </pre>
    );
  }

  validSpans.sort((a, b) => a.start - b.start);
  const first = validSpans[0];
  return (
    <pre className="whitespace-pre-wrap font-mono text-xs leading-5 text-zinc-700">
      {content.slice(0, first.start)}
      <mark className="rounded bg-amber-100 px-0.5 text-zinc-950 ring-1 ring-amber-300">
        {content.slice(first.start, first.end)}
      </mark>
      {content.slice(first.end)}
    </pre>
  );
}

function logToResult(log: QueryLogSummary): QueryResult {
  return {
    query_log_id: log.id,
    request_id: log.request_id,
    query: log.query_text,
    status: log.status,
    answer: log.answer ?? "",
    refusal_reason: log.refusal_reason,
    citation_valid: Boolean(log.citation_valid),
    citations: log.citations,
    retrieved_chunks: log.retrieved_chunks,
    verification: {
      final_status: log.status,
      citation_valid: Boolean(log.citation_valid),
      citations: log.citations,
      invalid_chunk_ids: log.verification_details.invalid_chunk_ids ?? [],
      ungrounded_quotes: log.verification_details.ungrounded_quotes ?? [],
      invalid_inline_ids: log.verification_details.invalid_inline_ids ?? [],
      unlinked_inline_ids: log.verification_details.unlinked_inline_ids ?? [],
      failure_reasons: log.verification_details.failure_reasons ?? [],
    },
    retrieval_config: {
      top_k: log.retrieved_chunks.length || 5,
      candidate_k: 25,
      rrf_k: 60,
      vector_weight: 1.0,
      lexical_weight: 1.0,
      min_rrf_score: 0.012,
      min_vector_similarity: 0.45,
      min_lexical_override_score: 0.25,
    },
    max_rrf_score: log.max_rrf_score,
    max_vector_similarity: log.max_vector_similarity,
    timings: {
      retrieval_ms: 0,
      generation_ms: 0,
      total_ms: log.latency_ms,
    },
    model_name: log.model_name,
    prompt_version: log.prompt_version,
    token_usage: { input_tokens: 0, output_tokens: 0, total_tokens: 0 },
  };
}

export function QueryInspectorView() {
  const [queryText, setQueryText] = useState(PRESET_QUERIES[0].query);
  const [topK, setTopK] = useState(5);
  const [minRrf, setMinRrf] = useState(0.012);
  const [minVecSim, setMinVecSim] = useState(0.45);
  const [promptVersion, setPromptVersion] = useState("v1");
  const [strictCitations, setStrictCitations] = useState(true);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeResult, setActiveResult] = useState<QueryResult | null>(null);
  const [recentLogs, setRecentLogs] = useState<QueryLogSummary[]>([]);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const chunkRefs = useRef<Record<string, HTMLDivElement | null>>({});

  async function refreshLogs() {
    try {
      const logs = await api.getQueryLogs(20);
      setRecentLogs(logs);
    } catch {
      // Non-fatal on initial load before DB populates.
    }
  }

  useEffect(() => {
    void refreshLogs();
  }, []);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!queryText.trim()) return;
    setLoading(true);
    setError(null);
    setSelectedChunkId(null);
    try {
      const res = await api.runQuery({
        query: queryText.trim(),
        top_k: topK,
        min_rrf_score: minRrf,
        min_vector_similarity: minVecSim,
        prompt_version: promptVersion,
        strict_citations: strictCitations,
      });
      setActiveResult(res);
      void refreshLogs();
    } catch (err) {
      if (err instanceof ApiProblemError) {
        setError(`${err.status}: ${err.message}${err.requestId ? ` (req ${err.requestId})` : ""}`);
      } else {
        setError(err instanceof Error ? err.message : "Query execution failed.");
      }
    } finally {
      setLoading(false);
    }
  }

  function handleSelectChunk(chunkId: string) {
    setSelectedChunkId(chunkId);
    const el = chunkRefs.current[chunkId];
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  const retrievedIds = useMemo(
    () => new Set((activeResult?.retrieved_chunks ?? []).map((c) => c.chunk_id)),
    [activeResult]
  );

  const verifiedMap = useMemo(() => {
    const map = new Map<string, VerifiedCitation>();
    for (const c of activeResult?.citations ?? []) {
      map.set(c.chunk_id, c);
    }
    return map;
  }, [activeResult]);

  const quotesByChunk = useMemo(() => {
    const map = new Map<string, string[]>();
    for (const c of activeResult?.citations ?? []) {
      const existing = map.get(c.chunk_id) ?? [];
      existing.push(c.quote);
      map.set(c.chunk_id, existing);
    }
    return map;
  }, [activeResult]);

  return (
    <div className="space-y-4">
      <form
        onSubmit={handleSubmit}
        className="rounded-md border border-zinc-200 bg-white p-4 shadow-xs"
      >
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <label htmlFor="query-input" className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
            Query Input
          </label>
          <div className="flex flex-wrap items-center gap-1.5">
            {PRESET_QUERIES.map((preset) => (
              <button
                key={preset.label}
                type="button"
                onClick={() => setQueryText(preset.query)}
                className="rounded border border-zinc-200 bg-zinc-50 px-2 py-0.5 font-mono text-[11px] text-zinc-700 hover:border-zinc-400 hover:bg-zinc-100"
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>

        <textarea
          id="query-input"
          rows={2}
          value={queryText}
          onChange={(e) => setQueryText(e.target.value)}
          placeholder="Ask a technical question against indexed documentation..."
          className="w-full rounded border border-zinc-300 bg-zinc-50 px-3 py-2 font-mono text-xs text-zinc-900 focus:border-zinc-700 focus:bg-white focus:outline-none"
        />

        <div className="mt-3 flex flex-wrap items-end justify-between gap-3 border-t border-zinc-100 pt-3">
          <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
            <label className="flex items-center gap-1.5 text-zinc-600">
              <span>top_k</span>
              <input
                type="number"
                min={1}
                max={25}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-14 rounded border border-zinc-300 px-1.5 py-1 text-zinc-900"
              />
            </label>
            <label className="flex items-center gap-1.5 text-zinc-600">
              <span>min_rrf</span>
              <input
                type="number"
                step="0.001"
                min={0}
                max={2}
                value={minRrf}
                onChange={(e) => setMinRrf(Number(e.target.value))}
                className="w-20 rounded border border-zinc-300 px-1.5 py-1 text-zinc-900"
              />
            </label>
            <label className="flex items-center gap-1.5 text-zinc-600">
              <span>min_vec_sim</span>
              <input
                type="number"
                step="0.05"
                min={0}
                max={1}
                value={minVecSim}
                onChange={(e) => setMinVecSim(Number(e.target.value))}
                className="w-16 rounded border border-zinc-300 px-1.5 py-1 text-zinc-900"
              />
            </label>
            <label className="flex items-center gap-1.5 text-zinc-600">
              <span>prompt</span>
              <select
                value={promptVersion}
                onChange={(e) => setPromptVersion(e.target.value)}
                className="rounded border border-zinc-300 bg-white px-2 py-1 text-zinc-900"
              >
                <option value="v1">v1</option>
                <option value="v2">v2</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5 text-zinc-600">
              <input
                type="checkbox"
                checked={strictCitations}
                onChange={(e) => setStrictCitations(e.target.checked)}
                className="rounded border-zinc-300"
              />
              <span>strict_citations</span>
            </label>
          </div>

          <button
            type="submit"
            disabled={loading || !queryText.trim()}
            className="rounded bg-zinc-900 px-4 py-1.5 font-mono text-xs font-medium text-white hover:bg-zinc-800 disabled:cursor-not-allowed disabled:bg-zinc-400"
          >
            {loading ? "Executing..." : "Run Query"}
          </button>
        </div>

        {error && (
          <div className="mt-3 rounded border border-rose-300 bg-rose-50 px-3 py-2 font-mono text-xs text-rose-900">
            {error}
          </div>
        )}
      </form>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-5">
          <section className="rounded-md border border-zinc-200 bg-white p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 pb-2">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
                Response & Grounding Audit
              </h2>
              {activeResult && (
                <div className="flex items-center gap-1.5">
                  <StatusBadge
                    label={activeResult.status}
                    tone={statusTone(activeResult.status)}
                  />
                  <StatusBadge
                    label={
                      activeResult.citation_valid ? "citations: valid" : "citations: unverified"
                    }
                    tone={activeResult.citation_valid ? "success" : "danger"}
                  />
                </div>
              )}
            </div>

            {!activeResult ? (
              <p className="font-mono text-xs text-zinc-500">
                Run a query or select a recent trace below to inspect grounding and RRF ranks.
              </p>
            ) : (
              <div className="space-y-4">
                <AnswerWithClickableCitations
                  answer={activeResult.answer}
                  retrievedIds={retrievedIds}
                  verifiedMap={verifiedMap}
                  selectedChunkId={selectedChunkId}
                  onSelectChunk={handleSelectChunk}
                />

                {activeResult.refusal_reason && (
                  <div className="rounded border border-amber-300 bg-amber-50 p-2.5 font-mono text-xs text-amber-900">
                    <div className="font-semibold">Gate Reason</div>
                    <div className="mt-0.5">{activeResult.refusal_reason}</div>
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2 rounded border border-zinc-200 bg-zinc-50 p-2.5 font-mono text-[11px] text-zinc-700">
                  <div>
                    <span className="text-zinc-500">request_id:</span> {activeResult.request_id}
                  </div>
                  <div>
                    <span className="text-zinc-500">model:</span>{" "}
                    {activeResult.model_name ?? "short-circuited"}
                  </div>
                  <div>
                    <span className="text-zinc-500">max_rrf:</span>{" "}
                    {activeResult.max_rrf_score.toFixed(5)}
                  </div>
                  <div>
                    <span className="text-zinc-500">max_vec_sim:</span>{" "}
                    {activeResult.max_vector_similarity.toFixed(4)}
                  </div>
                  <div>
                    <span className="text-zinc-500">retrieval:</span>{" "}
                    {activeResult.timings.retrieval_ms.toFixed(1)} ms
                  </div>
                  <div>
                    <span className="text-zinc-500">generation:</span>{" "}
                    {activeResult.timings.generation_ms.toFixed(1)} ms
                  </div>
                  <div>
                    <span className="text-zinc-500">total:</span>{" "}
                    {activeResult.timings.total_ms.toFixed(1)} ms
                  </div>
                  <div>
                    <span className="text-zinc-500">tokens:</span>{" "}
                    {activeResult.token_usage.total_tokens}
                  </div>
                </div>

                {activeResult.citations.length > 0 && (
                  <div>
                    <h3 className="mb-1.5 font-mono text-[11px] font-semibold uppercase text-zinc-500">
                      Citations ({activeResult.citations.length})
                    </h3>
                    <div className="space-y-1.5">
                      {activeResult.citations.map((cit, i) => (
                        <button
                          key={`${cit.chunk_id}-${i}`}
                          type="button"
                          onClick={() => handleSelectChunk(cit.chunk_id)}
                          className="w-full rounded border border-zinc-200 bg-zinc-50 p-2 text-left hover:border-zinc-400"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-mono text-[11px] font-semibold text-zinc-900">
                              [{cit.chunk_id}]
                            </span>
                            <StatusBadge
                              label={cit.verified ? "verified" : cit.reason ?? "unverified"}
                              tone={cit.verified ? "success" : "danger"}
                            />
                          </div>
                          <p className="mt-1 font-mono text-[11px] text-zinc-600 line-clamp-2">
                            "{cit.quote}"
                          </p>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {activeResult.verification.failure_reasons.length > 0 && (
                  <div className="rounded border border-rose-300 bg-rose-50 p-2.5 font-mono text-[11px] text-rose-900">
                    <div className="font-semibold">Verification Failures</div>
                    <ul className="mt-1 list-disc pl-4">
                      {activeResult.verification.failure_reasons.map((r, idx) => (
                        <li key={idx}>{r}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}
          </section>

          <section className="rounded-md border border-zinc-200 bg-white p-4">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
                Recent Query Logs ({recentLogs.length})
              </h2>
              <button
                type="button"
                onClick={() => void refreshLogs()}
                className="font-mono text-[11px] text-zinc-500 hover:text-zinc-900"
              >
                refresh
              </button>
            </div>
            {recentLogs.length === 0 ? (
              <p className="font-mono text-xs text-zinc-500">No persisted queries yet.</p>
            ) : (
              <div className="max-h-64 divide-y divide-zinc-100 overflow-y-auto">
                {recentLogs.map((log) => (
                  <button
                    key={log.id}
                    type="button"
                    onClick={() => {
                      setQueryText(log.query_text);
                      setActiveResult(logToResult(log));
                      setSelectedChunkId(null);
                    }}
                    className="flex w-full items-start justify-between gap-2 py-2 text-left hover:bg-zinc-50"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-xs text-zinc-900">{log.query_text}</div>
                      <div className="mt-0.5 font-mono text-[10px] text-zinc-500">
                        #{log.id} | rrf={log.max_rrf_score.toFixed(4)} | {log.latency_ms.toFixed(0)}ms
                      </div>
                    </div>
                    <StatusBadge label={log.status} tone={statusTone(log.status)} />
                  </button>
                ))}
              </div>
            )}
          </section>
        </div>

        <div className="lg:col-span-7">
          <section className="rounded-md border border-zinc-200 bg-white p-4">
            <div className="mb-3 flex items-center justify-between border-b border-zinc-100 pb-2">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
                Retrieved Chunks & RRF Rank Breakdown
              </h2>
              <span className="font-mono text-[11px] text-zinc-500">
                {activeResult ? `${activeResult.retrieved_chunks.length} chunks` : "0 chunks"}
              </span>
            </div>

            {!activeResult || activeResult.retrieved_chunks.length === 0 ? (
              <p className="font-mono text-xs text-zinc-500">
                No chunks retrieved yet. Execute a query to inspect vector vs. lexical ranks.
              </p>
            ) : (
              <div className="space-y-3">
                <div className="overflow-x-auto rounded border border-zinc-200">
                  <table className="w-full border-collapse text-left font-mono text-[11px]">
                    <thead className="bg-zinc-50 text-zinc-600">
                      <tr className="border-b border-zinc-200">
                        <th className="px-2.5 py-1.5">RRF #</th>
                        <th className="px-2.5 py-1.5">chunk_id</th>
                        <th className="px-2.5 py-1.5">Vector Rank (Sim)</th>
                        <th className="px-2.5 py-1.5">Lexical Rank (Score)</th>
                        <th className="px-2.5 py-1.5 text-right">RRF Score</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-100">
                      {activeResult.retrieved_chunks.map((chunk: RetrievedChunk, idx: number) => {
                        const isSelected = selectedChunkId === chunk.chunk_id;
                        const isCited = verifiedMap.has(chunk.chunk_id);
                        return (
                          <tr
                            key={chunk.chunk_id}
                            onClick={() => handleSelectChunk(chunk.chunk_id)}
                            className={`cursor-pointer hover:bg-zinc-50 ${
                              isSelected ? "bg-zinc-100 font-semibold" : ""
                            }`}
                          >
                            <td className="px-2.5 py-1.5 text-zinc-500">#{idx + 1}</td>
                            <td className="px-2.5 py-1.5 text-zinc-900">
                              {chunk.chunk_id}
                              {isCited && (
                                <span className="ml-1.5 rounded bg-emerald-100 px-1 py-0.5 text-[10px] text-emerald-800">
                                  cited
                                </span>
                              )}
                            </td>
                            <td className="px-2.5 py-1.5 text-zinc-700">
                              {chunk.vector_rank !== null
                                ? `#${chunk.vector_rank} (${chunk.vector_similarity.toFixed(4)})`
                                : "—"}
                            </td>
                            <td className="px-2.5 py-1.5 text-zinc-700">
                              {chunk.lexical_rank !== null
                                ? `#${chunk.lexical_rank} (${chunk.lexical_score.toFixed(4)})`
                                : "—"}
                            </td>
                            <td className="px-2.5 py-1.5 text-right font-semibold text-zinc-900">
                              {chunk.rrf_score.toFixed(5)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                <div className="space-y-3">
                  {activeResult.retrieved_chunks.map((chunk: RetrievedChunk, idx: number) => {
                    const isSelected = selectedChunkId === chunk.chunk_id;
                    const quotes = quotesByChunk.get(chunk.chunk_id) ?? [];
                    return (
                      <div
                        key={chunk.chunk_id}
                        ref={(el) => {
                          chunkRefs.current[chunk.chunk_id] = el;
                        }}
                        className={`rounded border p-3 transition ${
                          isSelected
                            ? "border-zinc-900 bg-zinc-50 ring-1 ring-zinc-900"
                            : "border-zinc-200 bg-white"
                        }`}
                      >
                        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 pb-2">
                          <div className="min-w-0">
                            <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
                              <span className="font-semibold text-zinc-900">
                                #{idx + 1} [{chunk.chunk_id}]
                              </span>
                              <span className="text-zinc-500">{chunk.source_uri}</span>
                            </div>
                            <div className="mt-0.5 text-xs font-medium text-zinc-700">
                              {chunk.heading}
                            </div>
                          </div>
                          <div className="flex items-center gap-1.5 font-mono text-[11px]">
                            <StatusBadge
                              label={`vec:${chunk.vector_rank ?? "-"} (${chunk.vector_similarity.toFixed(3)})`}
                            />
                            <StatusBadge
                              label={`lex:${chunk.lexical_rank ?? "-"} (${chunk.lexical_score.toFixed(3)})`}
                            />
                            <StatusBadge
                              label={`rrf:${chunk.rrf_score.toFixed(5)}`}
                              tone={isSelected ? "success" : "neutral"}
                            />
                          </div>
                        </div>

                        <HighlightedChunkText content={chunk.content} quotes={quotes} />
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
