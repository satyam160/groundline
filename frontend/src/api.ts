import type {
  DocumentSummary,
  EvalRunComparison,
  EvalRunDetail,
  EvalRunSummary,
  HealthResponse,
  IngestResponse,
  QueryLogSummary,
  QueryResult,
} from "./types";

export class ApiProblemError extends Error {
  status: number;
  type: string;
  requestId?: string;

  constructor(message: string, status: number, type = "error", requestId?: string) {
    super(message);
    this.status = status;
    this.type = type;
    this.requestId = requestId;
  }
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const target = url.startsWith("/") && API_BASE ? `${API_BASE}${url}` : url;
  const response = await fetch(target, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    const reqId = response.headers.get("X-Request-ID") ?? undefined;
    try {
      const problem = (await response.json()) as {
        title?: string;
        detail?: string;
        type?: string;
        request_id?: string;
      };
      throw new ApiProblemError(
        problem.detail || problem.title || `HTTP ${response.status}`,
        response.status,
        problem.type,
        problem.request_id || reqId
      );
    } catch (err) {
      if (err instanceof ApiProblemError) throw err;
      throw new ApiProblemError(`HTTP ${response.status}`, response.status, "http_error", reqId);
    }
  }
  return (await response.json()) as T;
}

export const api = {
  getHealth: (): Promise<HealthResponse> => requestJson("/health"),
  getDocuments: (): Promise<DocumentSummary[]> => requestJson("/api/v1/documents"),
  ingestSampleDocs: (directoryPath = "data/sample_docs"): Promise<IngestResponse> =>
    requestJson("/api/v1/ingest", {
      method: "POST",
      body: JSON.stringify({ directory_path: directoryPath }),
    }),
  runQuery: (payload: {
    query: string;
    top_k?: number;
    min_rrf_score?: number;
    min_vector_similarity?: number;
    prompt_version?: string;
    strict_citations?: boolean;
  }): Promise<QueryResult> =>
    requestJson("/api/v1/query", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getQueryLogs: (limit = 25): Promise<QueryLogSummary[]> =>
    requestJson(`/api/v1/query-logs?limit=${limit}`),
  listEvalRuns: (limit = 50): Promise<EvalRunSummary[]> =>
    requestJson(`/api/v1/evals/runs?limit=${limit}`),
  getEvalRun: (runId: number): Promise<EvalRunDetail> =>
    requestJson(`/api/v1/evals/runs/${runId}`),
  runEval: (payload: {
    run_name: string;
    prompt_version?: string;
    top_k?: number;
    min_rrf_score?: number;
    min_vector_similarity?: number;
    strict_citations?: boolean;
  }): Promise<EvalRunDetail> =>
    requestJson("/api/v1/evals/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  compareEvalRuns: (baselineId: number, candidateId: number): Promise<EvalRunComparison> =>
    requestJson(
      `/api/v1/evals/compare?baseline_id=${baselineId}&candidate_id=${candidateId}`
    ),
};
