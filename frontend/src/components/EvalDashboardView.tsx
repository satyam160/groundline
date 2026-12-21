import { useEffect, useMemo, useState } from "react";
import { api, ApiProblemError } from "../api";
import type {
  EvalCaseDiff,
  EvalCaseOutcome,
  EvalRunComparison,
  EvalRunDetail,
  EvalRunSummary,
} from "../types";
import { StatusBadge, statusTone } from "./StatusBadge";

function formatPct(val: number): string {
  return `${(val * 100).toFixed(1)}%`;
}

function formatDelta(val: number, isLatency = false): string {
  const sign = val > 0 ? "+" : "";
  if (isLatency) {
    return `${sign}${val.toFixed(1)} ms`;
  }
  return `${sign}${(val * 100).toFixed(1)} pts`;
}

function deltaTone(val: number, lowerIsBetter = false): string {
  if (Math.abs(val) < 1e-6) return "text-zinc-500";
  const improved = lowerIsBetter ? val < 0 : val > 0;
  return improved ? "text-emerald-700" : "text-rose-700";
}

export function EvalDashboardView() {
  const [runs, setRuns] = useState<EvalRunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<number | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<EvalRunDetail | null>(null);
  const [baselineId, setBaselineId] = useState<number | "">("");
  const [candidateId, setCandidateId] = useState<number | "">("");
  const [comparison, setComparison] = useState<EvalRunComparison | null>(null);

  const [caseFilter, setCaseFilter] = useState<"all" | "failed" | "negative" | "answerable">(
    "all"
  );
  const [diffFilter, setDiffFilter] = useState<"all" | "changed" | "regressed" | "improved">(
    "all"
  );
  const [expandedCaseId, setExpandedCaseId] = useState<string | null>(null);

  const [runName, setRunName] = useState("experiment-v1");
  const [promptVersion, setPromptVersion] = useState("v1");
  const [topK, setTopK] = useState(5);
  const [minRrf, setMinRrf] = useState(0.012);
  const [runningEval, setRunningEval] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadRuns() {
    try {
      const list = await api.listEvalRuns(50);
      setRuns(list);
      if (list.length > 0 && selectedRunId === null) {
        setSelectedRunId(list[0].id);
      }
      if (list.length >= 2 && baselineId === "" && candidateId === "") {
        setBaselineId(list[1].id);
        setCandidateId(list[0].id);
      }
    } catch (err) {
      if (err instanceof ApiProblemError) {
        setError(`${err.status}: ${err.message}`);
      }
    }
  }

  useEffect(() => {
    void loadRuns();
  }, []);

  useEffect(() => {
    if (selectedRunId === null) {
      setSelectedDetail(null);
      return;
    }
    let cancelled = false;
    api
      .getEvalRun(selectedRunId)
      .then((detail) => {
        if (!cancelled) {
          setSelectedDetail(detail);
          setExpandedCaseId(null);
        }
      })
      .catch((err) => {
        if (!cancelled && err instanceof ApiProblemError) {
          setError(`${err.status}: ${err.message}`);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selectedRunId]);

  useEffect(() => {
    if (baselineId === "" || candidateId === "") {
      setComparison(null);
      return;
    }
    let cancelled = false;
    api
      .compareEvalRuns(Number(baselineId), Number(candidateId))
      .then((comp) => {
        if (!cancelled) setComparison(comp);
      })
      .catch((err) => {
        if (!cancelled && err instanceof ApiProblemError) {
          setError(`${err.status}: ${err.message}`);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [baselineId, candidateId]);

  async function handleRunEval(e: React.FormEvent) {
    e.preventDefault();
    if (!runName.trim()) return;
    setRunningEval(true);
    setError(null);
    try {
      const detail = await api.runEval({
        run_name: runName.trim(),
        prompt_version: promptVersion,
        top_k: topK,
        min_rrf_score: minRrf,
      });
      setSelectedRunId(detail.id);
      setSelectedDetail(detail);
      const updated = await api.listEvalRuns(50);
      setRuns(updated);
      if (updated.length >= 2) {
        setBaselineId(updated[1].id);
        setCandidateId(updated[0].id);
      }
    } catch (err) {
      if (err instanceof ApiProblemError) {
        setError(`${err.status}: ${err.message}${err.requestId ? ` (req ${err.requestId})` : ""}`);
      } else {
        setError(err instanceof Error ? err.message : "Evaluation failed.");
      }
    } finally {
      setRunningEval(false);
    }
  }

  const filteredCases = useMemo(() => {
    const cases = selectedDetail?.cases ?? [];
    return cases.filter((c) => {
      if (caseFilter === "failed") return !c.passed;
      if (caseFilter === "negative") return c.should_refuse;
      if (caseFilter === "answerable") return !c.should_refuse;
      return true;
    });
  }, [selectedDetail, caseFilter]);

  const filteredDiffs = useMemo(() => {
    const diffs = comparison?.case_diffs ?? [];
    return diffs.filter((d) => {
      if (diffFilter === "regressed") return d.transition === "regressed";
      if (diffFilter === "improved") return d.transition === "improved";
      if (diffFilter === "changed") {
        return d.transition === "improved" || d.transition === "regressed";
      }
      return true;
    });
  }, [comparison, diffFilter]);

  return (
    <div className="space-y-4">
      <form
        onSubmit={handleRunEval}
        className="flex flex-wrap items-end justify-between gap-3 rounded-md border border-zinc-200 bg-white p-4"
      >
        <div className="flex flex-wrap items-end gap-3 font-mono text-xs">
          <label className="flex flex-col gap-1 text-zinc-600">
            <span>run_name</span>
            <input
              type="text"
              value={runName}
              onChange={(e) => setRunName(e.target.value)}
              className="w-44 rounded border border-zinc-300 px-2 py-1 text-zinc-900"
            />
          </label>
          <label className="flex flex-col gap-1 text-zinc-600">
            <span>prompt_version</span>
            <select
              value={promptVersion}
              onChange={(e) => setPromptVersion(e.target.value)}
              className="rounded border border-zinc-300 bg-white px-2 py-1 text-zinc-900"
            >
              <option value="v1">v1</option>
              <option value="v2">v2</option>
            </select>
          </label>
          <label className="flex flex-col gap-1 text-zinc-600">
            <span>top_k</span>
            <input
              type="number"
              min={1}
              max={25}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-16 rounded border border-zinc-300 px-2 py-1 text-zinc-900"
            />
          </label>
          <label className="flex flex-col gap-1 text-zinc-600">
            <span>min_rrf_score</span>
            <input
              type="number"
              step="0.001"
              min={0}
              max={2}
              value={minRrf}
              onChange={(e) => setMinRrf(Number(e.target.value))}
              className="w-24 rounded border border-zinc-300 px-2 py-1 text-zinc-900"
            />
          </label>
        </div>

        <button
          type="submit"
          disabled={runningEval || !runName.trim()}
          className="rounded bg-zinc-900 px-4 py-1.5 font-mono text-xs font-medium text-white hover:bg-zinc-800 disabled:cursor-not-allowed disabled:bg-zinc-400"
        >
          {runningEval ? "Running Golden Set..." : "Run Evaluation"}
        </button>
      </form>

      {error && (
        <div className="rounded border border-rose-300 bg-rose-50 px-3 py-2 font-mono text-xs text-rose-900">
          {error}
        </div>
      )}

      <section className="rounded-md border border-zinc-200 bg-white p-4">
        <div className="mb-3 flex items-center justify-between border-b border-zinc-100 pb-2">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
            Historical Evaluation Runs ({runs.length})
          </h2>
          <button
            type="button"
            onClick={() => void loadRuns()}
            className="font-mono text-[11px] text-zinc-500 hover:text-zinc-900"
          >
            refresh
          </button>
        </div>

        {runs.length === 0 ? (
          <p className="font-mono text-xs text-zinc-500">
            No evaluation runs recorded yet. Trigger an evaluation above or via eval/run_eval.py.
          </p>
        ) : (
          <div className="overflow-x-auto rounded border border-zinc-200">
            <table className="w-full border-collapse text-left font-mono text-xs">
              <thead className="bg-zinc-50 text-[11px] text-zinc-600">
                <tr className="border-b border-zinc-200">
                  <th className="px-3 py-2">ID</th>
                  <th className="px-3 py-2">Run Name</th>
                  <th className="px-3 py-2">Prompt</th>
                  <th className="px-3 py-2">top_k</th>
                  <th className="px-3 py-2">min_rrf</th>
                  <th className="px-3 py-2">Hit@K</th>
                  <th className="px-3 py-2">MRR</th>
                  <th className="px-3 py-2">Refusal Acc</th>
                  <th className="px-3 py-2">Citation Valid</th>
                  <th className="px-3 py-2">p50 / p95</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100">
                {runs.map((run) => {
                  const isSelected = selectedRunId === run.id;
                  const topKVal = String(run.config.top_k ?? "-");
                  const minRrfVal =
                    typeof run.config.min_rrf_score === "number"
                      ? run.config.min_rrf_score.toFixed(3)
                      : "-";
                  return (
                    <tr
                      key={run.id}
                      onClick={() => setSelectedRunId(run.id)}
                      className={`cursor-pointer hover:bg-zinc-50 ${
                        isSelected ? "bg-zinc-100 font-semibold" : ""
                      }`}
                    >
                      <td className="px-3 py-2 text-zinc-500">#{run.id}</td>
                      <td className="px-3 py-2 text-zinc-900">{run.run_name}</td>
                      <td className="px-3 py-2">
                        <StatusBadge label={run.prompt_version} />
                      </td>
                      <td className="px-3 py-2">{topKVal}</td>
                      <td className="px-3 py-2">{minRrfVal}</td>
                      <td className="px-3 py-2">{formatPct(run.metrics.hit_at_k)}</td>
                      <td className="px-3 py-2">{run.metrics.mrr.toFixed(3)}</td>
                      <td className="px-3 py-2">{formatPct(run.metrics.refusal_accuracy)}</td>
                      <td className="px-3 py-2">{formatPct(run.metrics.citation_validity)}</td>
                      <td className="px-3 py-2 text-zinc-600">
                        {run.metrics.p50_latency_ms.toFixed(0)} /{" "}
                        {run.metrics.p95_latency_ms.toFixed(0)} ms
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {runs.length >= 2 && (
        <section className="rounded-md border border-zinc-200 bg-white p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 pb-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
              Side-by-Side Config & Metric Diff
            </h2>
            <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
              <label className="flex items-center gap-1.5 text-zinc-600">
                <span>baseline:</span>
                <select
                  value={baselineId}
                  onChange={(e) => setBaselineId(e.target.value ? Number(e.target.value) : "")}
                  className="rounded border border-zinc-300 bg-white px-2 py-1 text-zinc-900"
                >
                  {runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      #{r.id} {r.run_name} ({r.prompt_version})
                    </option>
                  ))}
                </select>
              </label>
              <span className="text-zinc-400">vs</span>
              <label className="flex items-center gap-1.5 text-zinc-600">
                <span>candidate:</span>
                <select
                  value={candidateId}
                  onChange={(e) => setCandidateId(e.target.value ? Number(e.target.value) : "")}
                  className="rounded border border-zinc-300 bg-white px-2 py-1 text-zinc-900"
                >
                  {runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      #{r.id} {r.run_name} ({r.prompt_version})
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </div>

          {comparison && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-2 md:grid-cols-6">
                {[
                  {
                    label: "Hit@K",
                    base: formatPct(comparison.baseline.metrics.hit_at_k),
                    cand: formatPct(comparison.candidate.metrics.hit_at_k),
                    delta: comparison.deltas.hit_at_k ?? 0,
                    isLatency: false,
                    lowerIsBetter: false,
                  },
                  {
                    label: "MRR",
                    base: comparison.baseline.metrics.mrr.toFixed(3),
                    cand: comparison.candidate.metrics.mrr.toFixed(3),
                    delta: comparison.deltas.mrr ?? 0,
                    isLatency: false,
                    lowerIsBetter: false,
                  },
                  {
                    label: "Refusal Acc",
                    base: formatPct(comparison.baseline.metrics.refusal_accuracy),
                    cand: formatPct(comparison.candidate.metrics.refusal_accuracy),
                    delta: comparison.deltas.refusal_accuracy ?? 0,
                    isLatency: false,
                    lowerIsBetter: false,
                  },
                  {
                    label: "Citation Valid",
                    base: formatPct(comparison.baseline.metrics.citation_validity),
                    cand: formatPct(comparison.candidate.metrics.citation_validity),
                    delta: comparison.deltas.citation_validity ?? 0,
                    isLatency: false,
                    lowerIsBetter: false,
                  },
                  {
                    label: "p50 Latency",
                    base: `${comparison.baseline.metrics.p50_latency_ms.toFixed(0)}ms`,
                    cand: `${comparison.candidate.metrics.p50_latency_ms.toFixed(0)}ms`,
                    delta: comparison.deltas.p50_latency_ms ?? 0,
                    isLatency: true,
                    lowerIsBetter: true,
                  },
                  {
                    label: "p95 Latency",
                    base: `${comparison.baseline.metrics.p95_latency_ms.toFixed(0)}ms`,
                    cand: `${comparison.candidate.metrics.p95_latency_ms.toFixed(0)}ms`,
                    delta: comparison.deltas.p95_latency_ms ?? 0,
                    isLatency: true,
                    lowerIsBetter: true,
                  },
                ].map((card) => (
                  <div
                    key={card.label}
                    className="rounded border border-zinc-200 bg-zinc-50 p-2.5 font-mono"
                  >
                    <div className="text-[10px] uppercase text-zinc-500">{card.label}</div>
                    <div className="mt-1 text-xs text-zinc-900">
                      {card.base} -&gt; <span className="font-semibold">{card.cand}</span>
                    </div>
                    <div
                      className={`mt-0.5 text-[11px] font-semibold ${deltaTone(
                        card.delta,
                        card.lowerIsBetter
                      )}`}
                    >
                      {card.label === "MRR"
                        ? `${card.delta > 0 ? "+" : ""}${card.delta.toFixed(3)}`
                        : formatDelta(card.delta, card.isLatency)}
                    </div>
                  </div>
                ))}
              </div>

              <div>
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-[11px] text-zinc-600">
                    Case Transitions ({filteredDiffs.length})
                  </span>
                  <div className="flex gap-1 font-mono text-[11px]">
                    {(["all", "changed", "regressed", "improved"] as const).map((tab) => (
                      <button
                        key={tab}
                        type="button"
                        onClick={() => setDiffFilter(tab)}
                        className={`rounded border px-2 py-0.5 ${
                          diffFilter === tab
                            ? "border-zinc-900 bg-zinc-900 text-white"
                            : "border-zinc-200 bg-white text-zinc-700 hover:bg-zinc-50"
                        }`}
                      >
                        {tab}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="max-h-60 overflow-y-auto rounded border border-zinc-200">
                  <table className="w-full border-collapse text-left font-mono text-[11px]">
                    <thead className="sticky top-0 bg-zinc-50 text-zinc-600">
                      <tr className="border-b border-zinc-200">
                        <th className="px-2.5 py-1.5">Case</th>
                        <th className="px-2.5 py-1.5">Query</th>
                        <th className="px-2.5 py-1.5">Baseline</th>
                        <th className="px-2.5 py-1.5">Candidate</th>
                        <th className="px-2.5 py-1.5">Transition</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-100">
                      {filteredDiffs.map((diff: EvalCaseDiff) => (
                        <tr key={diff.case_id}>
                          <td className="px-2.5 py-1.5 font-semibold text-zinc-900">
                            {diff.case_id}
                          </td>
                          <td className="max-w-md truncate px-2.5 py-1.5 text-zinc-700">
                            {diff.query_text}
                          </td>
                          <td className="px-2.5 py-1.5">{diff.baseline_status ?? "-"}</td>
                          <td className="px-2.5 py-1.5">{diff.candidate_status ?? "-"}</td>
                          <td className="px-2.5 py-1.5">
                            <StatusBadge
                              label={diff.transition}
                              tone={statusTone(diff.transition)}
                            />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      {selectedDetail && (
        <section className="rounded-md border border-zinc-200 bg-white p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 pb-2">
            <div>
              <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
                Run #{selectedDetail.id} Case Drill-Down ({selectedDetail.run_name})
              </h2>
              <div className="mt-0.5 font-mono text-[11px] text-zinc-500">
                config: {JSON.stringify(selectedDetail.config)}
              </div>
            </div>
            <div className="flex gap-1 font-mono text-[11px]">
              {(["all", "failed", "answerable", "negative"] as const).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setCaseFilter(tab)}
                  className={`rounded border px-2 py-0.5 ${
                    caseFilter === tab
                      ? "border-zinc-900 bg-zinc-900 text-white"
                      : "border-zinc-200 bg-white text-zinc-700 hover:bg-zinc-50"
                  }`}
                >
                  {tab}
                </button>
              ))}
            </div>
          </div>

          <div className="divide-y divide-zinc-200 rounded border border-zinc-200">
            {filteredCases.length === 0 ? (
              <div className="p-3 font-mono text-xs text-zinc-500">
                No test cases match the active filter.
              </div>
            ) : (
              filteredCases.map((c: EvalCaseOutcome) => {
                const isExpanded = expandedCaseId === c.case_id;
                return (
                  <div key={c.case_id} className="bg-white">
                    <button
                      type="button"
                      onClick={() => setExpandedCaseId(isExpanded ? null : c.case_id)}
                      className="flex w-full flex-wrap items-center justify-between gap-2 px-3 py-2 text-left hover:bg-zinc-50"
                    >
                      <div className="flex min-w-0 flex-1 items-center gap-2">
                        <span className="font-mono text-xs font-semibold text-zinc-900">
                          {c.case_id}
                        </span>
                        <StatusBadge
                          label={c.passed ? "PASS" : "FAIL"}
                          tone={c.passed ? "success" : "danger"}
                        />
                        <StatusBadge label={c.actual_status} tone={statusTone(c.actual_status)} />
                        <span className="truncate text-xs text-zinc-800">{c.query_text}</span>
                      </div>
                      <div className="font-mono text-[11px] text-zinc-500">
                        rr={c.reciprocal_rank.toFixed(2)} | rrf={c.max_rrf_score.toFixed(4)} |{" "}
                        {c.latency_ms.toFixed(0)}ms
                      </div>
                    </button>

                    {isExpanded && (
                      <div className="space-y-2 border-t border-zinc-100 bg-zinc-50 p-3 font-mono text-xs">
                        {c.failure_reason && (
                          <div className="rounded border border-rose-300 bg-rose-50 p-2 text-rose-900">
                            failure_reason: {c.failure_reason}
                          </div>
                        )}
                        <div className="text-zinc-700">
                          <span className="text-zinc-500">category:</span> {c.category} |{" "}
                          <span className="text-zinc-500">should_refuse:</span>{" "}
                          {String(c.should_refuse)} |{" "}
                          <span className="text-zinc-500">expected_sources:</span>{" "}
                          {c.expected_sources.join(", ") || "none"}
                        </div>
                        {c.answer && (
                          <div className="rounded border border-zinc-200 bg-white p-2 font-sans text-xs text-zinc-800">
                            {c.answer}
                          </div>
                        )}
                        {c.retrieved_chunks.length > 0 && (
                          <div className="overflow-x-auto rounded border border-zinc-200 bg-white">
                            <table className="w-full border-collapse text-left text-[11px]">
                              <thead className="bg-zinc-50 text-zinc-600">
                                <tr className="border-b border-zinc-200">
                                  <th className="px-2 py-1">chunk_id</th>
                                  <th className="px-2 py-1">source</th>
                                  <th className="px-2 py-1">vec</th>
                                  <th className="px-2 py-1">lex</th>
                                  <th className="px-2 py-1">rrf</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-zinc-100">
                                {c.retrieved_chunks.map((ch) => (
                                  <tr key={ch.chunk_id}>
                                    <td className="px-2 py-1">{ch.chunk_id}</td>
                                    <td className="px-2 py-1 text-zinc-600">{ch.source_uri}</td>
                                    <td className="px-2 py-1">
                                      {ch.vector_rank ?? "-"} ({ch.vector_similarity.toFixed(3)})
                                    </td>
                                    <td className="px-2 py-1">
                                      {ch.lexical_rank ?? "-"} ({ch.lexical_score.toFixed(3)})
                                    </td>
                                    <td className="px-2 py-1">{ch.rrf_score.toFixed(5)}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </section>
      )}
    </div>
  );
}
