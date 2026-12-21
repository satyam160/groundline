export type QueryStatus = "answered" | "insufficient_context" | "verification_failed";

export interface HealthResponse {
  status: "ok";
  database: "connected";
  pgvector: boolean;
  llm_provider: string;
  embedding_provider: string;
  embedding_dimensions: number;
}

export interface DocumentSummary {
  id: number;
  source_uri: string;
  title: string;
  source_type: string;
  doc_sha256: string;
  chunk_size: number;
  chunk_overlap: number;
  chunk_count: number;
  updated_at: string;
}

export interface IngestResponse {
  total_documents: number;
  ingested_count: number;
  updated_count: number;
  skipped_count: number;
  embedded_chunks: number;
  reused_chunks: number;
}

export interface RetrievalConfig {
  top_k: number;
  candidate_k: number;
  rrf_k: number;
  vector_weight: number;
  lexical_weight: number;
  min_rrf_score: number;
  min_vector_similarity: number;
  min_lexical_override_score: number;
}

export interface RetrievedChunk {
  chunk_id: string;
  document_id: number;
  source_uri: string;
  document_title: string;
  chunk_index: number;
  heading: string;
  content: string;
  vector_rank: number | null;
  vector_similarity: number;
  lexical_rank: number | null;
  lexical_score: number;
  rrf_score: number;
}

export interface VerifiedCitation {
  chunk_id: string;
  quote: string;
  verified: boolean;
  reason: string | null;
  source_uri: string | null;
  heading: string | null;
}

export interface VerificationResult {
  final_status: QueryStatus;
  citation_valid: boolean;
  citations: VerifiedCitation[];
  invalid_chunk_ids: string[];
  ungrounded_quotes: string[];
  invalid_inline_ids: string[];
  unlinked_inline_ids: string[];
  failure_reasons: string[];
}

export interface QueryTimings {
  retrieval_ms: number;
  generation_ms: number;
  total_ms: number;
}

export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
}

export interface QueryResult {
  query_log_id: number | null;
  request_id: string;
  query: string;
  status: QueryStatus;
  answer: string;
  refusal_reason: string | null;
  citation_valid: boolean;
  citations: VerifiedCitation[];
  retrieved_chunks: RetrievedChunk[];
  verification: VerificationResult;
  retrieval_config: RetrievalConfig;
  max_rrf_score: number;
  max_vector_similarity: number;
  timings: QueryTimings;
  model_name: string | null;
  prompt_version: string;
  token_usage: TokenUsage;
}

export interface QueryLogSummary {
  id: number;
  request_id: string;
  query_text: string;
  status: QueryStatus;
  answer: string | null;
  refusal_reason: string | null;
  citation_valid: boolean | null;
  max_rrf_score: number;
  max_vector_similarity: number;
  latency_ms: number;
  model_name: string | null;
  prompt_version: string;
  created_at: string;
  citations: VerifiedCitation[];
  retrieved_chunks: RetrievedChunk[];
  verification_details: Partial<VerificationResult>;
}

export interface EvalAggregateMetrics {
  total_cases: number;
  answerable_cases: number;
  negative_cases: number;
  hit_at_k: number;
  mrr: number;
  refusal_accuracy: number;
  citation_validity: number;
  overall_pass_rate: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
}

export interface EvalRunSummary {
  id: number;
  run_name: string;
  dataset_path: string;
  prompt_version: string;
  config: Record<string, unknown>;
  metrics: EvalAggregateMetrics;
  created_at: string;
}

export interface EvalCaseOutcome {
  case_id: string;
  category: string;
  query_text: string;
  should_refuse: boolean;
  expected_sources: string[];
  actual_status: QueryStatus;
  hit: boolean;
  reciprocal_rank: number;
  refusal_correct: boolean;
  citation_valid: boolean | null;
  passed: boolean;
  answer: string | null;
  failure_reason: string | null;
  max_rrf_score: number;
  latency_ms: number;
  retrieved_chunks: RetrievedChunk[];
  citations: VerifiedCitation[];
}

export interface EvalRunDetail extends EvalRunSummary {
  cases: EvalCaseOutcome[];
}

export interface EvalCaseDiff {
  case_id: string;
  category: string;
  query_text: string;
  should_refuse: boolean;
  baseline_passed: boolean | null;
  candidate_passed: boolean | null;
  baseline_status: string | null;
  candidate_status: string | null;
  baseline_failure: string | null;
  candidate_failure: string | null;
  transition: "improved" | "regressed" | "unchanged_pass" | "unchanged_fail" | "changed_set";
}

export interface EvalRunComparison {
  baseline: EvalRunSummary;
  candidate: EvalRunSummary;
  deltas: Record<string, number>;
  case_diffs: EvalCaseDiff[];
}
