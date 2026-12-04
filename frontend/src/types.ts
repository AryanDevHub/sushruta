export interface HealthResponse {
  status: string;
  chunks_count: number;
  bm25_ready: boolean;
  dense_ready: boolean;
  dense_loading: boolean;
  models: string[];
  verifier_model: string;
  has_groq_key: boolean;
}

export interface CitationItem {
  sentence: string;
  chunk_id: string;
  doc_id: string;
  pubid?: string;
  char_start: number;
  char_end: number;
  quote: string;
  resolved: boolean;
  source_title?: string;
  url?: string;
  publication_date?: string;
  section_heading?: string;
}

export interface ClaimItem {
  statement: string;
  chunk_id: string;
  exact_quote: string;
}

export interface ClaimVerification {
  claim_index: number;
  chunk_id: string;
  statement: string;
  quote_resolved: boolean;
  entailed: boolean;
  reason: string;
}

export interface RetrievedChunk {
  chunk_id: string;
  doc_id: string;
  source?: string;
  title?: string;
  source_title?: string;
  url?: string;
  pub_date?: string;
  publication_date?: string;
  section_heading?: string;
  text?: string;
  chunk_text?: string;
  char_start: number;
  char_end: number;
  score?: number;
}

export interface TelemetryRecord {
  node: string;
  model: string;
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cost_usd: number;
}

export interface QueryResponse {
  question: string;
  abstained: boolean;
  abstain_reason: string;
  answer_text: string;
  decision: string;
  claims: ClaimItem[];
  draft_claims: ClaimItem[];
  verifications: ClaimVerification[];
  citations: CitationItem[];
  retrieved: RetrievedChunk[];
  retry_count: number;
  query_history: string[];
  trace: Record<string, unknown>[];
  telemetry: TelemetryRecord[];
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cost_usd: number;
  parse_ok: boolean;
  retriever_mode?: string;
}

export interface ModelComparisonRow {
  model: string;
  n_questions: number;
  recall_at_k: number;
  precision_at_k: number;
  mrr: number;
  faithfulness: number;
  answer_relevance: number;
  citation_correctness: number;
  hallucination_rate: number;
  citation_resolved_rate: number;
  abstention_accuracy: number;
  unanswerable_abstain_rate: number;
  false_abstention_rate: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  avg_tokens_per_query: number;
  cost_per_query_usd: number;
  total_cost_usd: number;
}

export interface DetailedPrediction {
  qid: string;
  model: string;
  answerable: boolean;
  ground_truth_chunk_ids: string[];
  expected_answer: string;
  question: string;
  abstained: boolean;
  abstain_reason: string;
  answer_text: string;
  retry_count: number;
  latency_ms: number;
  total_tokens: number;
  cost_usd: number;
  retrieved: RetrievedChunk[];
  citations: CitationItem[];
  judge?: {
    faithfulness: number;
    answer_relevance: number;
    citation_correctness: number;
    hallucinated: boolean;
    judge_label: "pass" | "fail";
    rationale: string;
  };
}

export interface EvaluationPayload {
  comparison: ModelComparisonRow[];
  metrics: Record<string, unknown>;
  predictions: DetailedPrediction[];
}
