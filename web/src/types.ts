export type Status =
  | "ANSWERED"
  | "PARTIALLY_SUPPORTED"
  | "NOT_FOUND"
  | "OUT_OF_SCOPE"
  | "BLOCKED"
  | "SYSTEM_ERROR";

export interface Citation {
  number: number;
  label: string;
  chunk_id: number;
  document_id: number;
  filename: string;
  title: string;
  section_path: string;
  page_start: number | null;
  page_end: number | null;
  snippet: string;
}

export interface Claim {
  text: string;
  citations: number[];
  quote: string | null;
}

export interface Answer {
  status: Status;
  text: string;
  claims: Claim[];
  citations: Citation[];
  notice: string;
  missing: string | null;
  removed_claims: number;
  cached: boolean;
  trace: Record<string, unknown>;
}

export interface Version {
  id: number;
  kb_id: number;
  number: number;
  status: "BUILDING" | "ACTIVE" | "RETIRED";
  embedding_model?: string;
  created_at?: string;
  activated_at?: string | null;
  documents: number;
  chunks: number;
}

export interface KnowledgeBase {
  id: number;
  name: string;
  description: string;
  active_version_id: number | null;
  versions: Version[];
}

export interface DocumentRow {
  id: number;
  filename: string;
  title: string;
  kind: string;
  page_count: number | null;
  chunk_count: number;
  status: "INDEXED" | "REJECTED";
  reject_reason: string | null;
  warnings: string[];
  created_at: string;
}

export interface UploadResult {
  status: "INDEXED" | "REJECTED" | "DUPLICATE";
  filename: string;
  chunk_count: number;
  reason: string | null;
}

export interface AppStatus {
  version: string;
  model_configured: boolean;
  model: string | null;
  embedder: string;
  reranker: string;
  demo_mode: boolean;
  auth_required: boolean;
  limits: {
    max_upload_bytes: number;
    max_documents_per_version: number;
    ask_per_minute: number;
    question_max_chars: number;
  };
}

export interface Passage {
  chunk_id: number;
  ordinal: number;
  text: string;
  section_path: string;
  page_start: number | null;
  page_end: number | null;
}

export interface PassageView extends Passage {
  document_id: number;
  filename: string;
  title: string;
  kind: string;
  before: Passage[];
  after: Passage[];
}

export interface Turn {
  id: string;
  question: string;
  answer?: Answer;
  stage?: string;
  error?: string;
}

export interface Conversation {
  id: string;
  kbId: number;
  title: string;
  updated: number;
  turns: Turn[];
}

export interface Hit {
  chunk_id: number;
  filename: string;
  section_path: string;
  text: string;
  score: number;
  keyword_rank: number | null;
  vector_rank: number | null;
  vector_similarity: number | null;
  fused_score: number | null;
  pre_rerank_rank: number | null;
  rerank_score: number | null;
}

export interface SearchOut {
  hits: Hit[];
  trace: Record<string, unknown>;
}

export interface EvalSummary {
  questions?: number;
  status_accuracy?: number;
  grounded_correct?: number;
  false_refusal_rate?: number;
  correct_abstention?: number;
  unsupported_claim_rate?: number;
  citation_precision?: number;
  latency_p50_ms?: number;
  latency_p95_ms?: number;
}

export interface EvalMeta {
  created?: string;
  model?: string;
  questions?: number;
  note?: string;
}

export interface EvalRun {
  name: string;
  meta: EvalMeta;
  summary: EvalSummary;
}

export interface EvalDetail extends EvalRun {
  by_type?: Record<string, { questions: number; status_accuracy: number }>;
  by_kind?: Record<
    string,
    { questions: number; status_accuracy: number; all_evidence_covered?: number | null; answer_text_correct?: number | null }
  >;
  wrong?: { id: string; expected: string; actual: string; reason: string }[];
}
