import { useEffect, useState } from "react";
import { api, ApiProblemError } from "./api";
import { EvalDashboardView } from "./components/EvalDashboardView";
import { QueryInspectorView } from "./components/QueryInspectorView";
import { StatusBadge } from "./components/StatusBadge";
import type { DocumentSummary, HealthResponse } from "./types";

type ActiveView = "inspector" | "evals";

export function App() {
  const [view, setView] = useState<ActiveView>("inspector");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [ingesting, setIngesting] = useState(false);
  const [bannerMessage, setBannerMessage] = useState<string | null>(null);

  async function refreshStatus() {
    try {
      const [h, d] = await Promise.all([api.getHealth(), api.getDocuments()]);
      setHealth(h);
      setDocs(d);
    } catch (err) {
      setHealth(null);
      if (err instanceof ApiProblemError) {
        setBannerMessage(`API error ${err.status}: ${err.message}`);
      }
    }
  }

  useEffect(() => {
    void refreshStatus();
  }, []);

  async function handleIngestSamples() {
    setIngesting(true);
    setBannerMessage(null);
    try {
      const res = await api.ingestSampleDocs("data/sample_docs");
      setBannerMessage(
        `Sample ingestion complete: ${res.ingested_count} ingested, ${res.updated_count} updated, ${res.skipped_count} skipped (${res.embedded_chunks} embedded, ${res.reused_chunks} reused).`
      );
      await refreshStatus();
    } catch (err) {
      setBannerMessage(
        err instanceof Error ? `Ingestion failed: ${err.message}` : "Ingestion failed."
      );
    } finally {
      setIngesting(false);
    }
  }

  const totalChunks = docs.reduce((acc, d) => acc + d.chunk_count, 0);

  return (
    <div className="min-h-screen bg-zinc-50 text-zinc-900">
      <header className="border-b border-zinc-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-4">
            <div className="flex items-baseline gap-2">
              <span className="font-mono text-sm font-bold tracking-tight text-zinc-950">
                groundline
              </span>
              <span className="font-mono text-[11px] text-zinc-500">
                RAG Grounding & Eval Console
              </span>
            </div>

            <nav className="flex items-center gap-1 rounded border border-zinc-200 bg-zinc-100 p-0.5 font-mono text-xs">
              <button
                type="button"
                onClick={() => setView("inspector")}
                className={`rounded px-2.5 py-1 transition ${
                  view === "inspector"
                    ? "bg-white font-semibold text-zinc-950 shadow-xs"
                    : "text-zinc-600 hover:text-zinc-900"
                }`}
              >
                Query & Grounding Inspector
              </button>
              <button
                type="button"
                onClick={() => setView("evals")}
                className={`rounded px-2.5 py-1 transition ${
                  view === "evals"
                    ? "bg-white font-semibold text-zinc-950 shadow-xs"
                    : "text-zinc-600 hover:text-zinc-900"
                }`}
              >
                Evaluation Runs Dashboard
              </button>
            </nav>
          </div>

          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
            {health ? (
              <>
                <StatusBadge
                  label={`pgvector:${health.pgvector ? "ready" : "missing"}`}
                  tone={health.pgvector ? "success" : "danger"}
                />
                <StatusBadge label={`${health.llm_provider} (${health.embedding_dimensions}d)`} />
                <StatusBadge label={`docs:${docs.length} chunks:${totalChunks}`} />
              </>
            ) : (
              <StatusBadge label="api:disconnected" tone="danger" />
            )}

            <button
              type="button"
              disabled={ingesting}
              onClick={() => void handleIngestSamples()}
              className="rounded border border-zinc-300 bg-white px-2.5 py-1 text-zinc-800 hover:bg-zinc-100 disabled:opacity-50"
            >
              {ingesting ? "Ingesting..." : "Sync Sample Docs"}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-4">
        {bannerMessage && (
          <div className="mb-3 flex items-center justify-between rounded border border-zinc-300 bg-white px-3 py-2 font-mono text-xs text-zinc-800">
            <span>{bannerMessage}</span>
            <button
              type="button"
              onClick={() => setBannerMessage(null)}
              className="text-zinc-500 hover:text-zinc-900"
            >
              dismiss
            </button>
          </div>
        )}

        {view === "inspector" ? <QueryInspectorView /> : <EvalDashboardView />}
      </main>
    </div>
  );
}
export default App;
