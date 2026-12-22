export type DocumentStatus = "pending" | "processing" | "indexed" | "failed";
export type ChunkModality = "text" | "table" | "chart";
export type RetrievalMode = "hybrid_rerank" | "hybrid" | "vector_only" | "fts_only";
export type ThemeMode = "light" | "dark";

export interface WorkspaceConfig {
  tenantId: string;
  apiKey: string;
  apiBaseUrl: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  checks: Record<string, string>;
  active_config?: {
    llm_provider: string;
    llm_model: string;
    embedding_provider: string;
    embedding_model: string;
    embedding_dimensions: number;
  };
}

export interface DocumentItem {
  id: string;
  tenant_id: string;
  filename: string;
  content_type: string;
  file_size_bytes: number;
  sha256_hash: string;
  status: DocumentStatus;
  deduplicated: boolean;
  page_count: number | null;
  chunk_count: number;
  modality_counts: Record<ChunkModality, number>;
  metadata: Record<string, unknown>;
  ingestion_meta: Record<string, unknown>;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  indexed_at: string | null;
}

export interface DocumentListResponse {
  items: DocumentItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface DocumentChunkItem {
  id: string;
  chunk_index: number;
  modality: ChunkModality;
  page_number: number | null;
  section_heading: string | null;
  content: string;
  token_count: number;
  asset_id: string | null;
  image_url: string | null;
  raw_metadata: Record<string, unknown>;
}

export interface DocumentChunkListResponse {
  document_id: string;
  total: number;
  limit: number;
  offset: number;
  items: DocumentChunkItem[];
}

export interface CitationItem {
  citation_index: number;
  document_id: string;
  filename: string;
  chunk_id: string;
  page_number: number | null;
  modality: ChunkModality;
  section_heading: string | null;
  excerpt: string;
  image_url: string | null;
}

export interface RetrievalCandidateDebug {
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number | null;
  modality: ChunkModality;
  section_heading: string | null;
  vector_rank: number | null;
  vector_score: number | null;
  fts_rank: number | null;
  fts_score: number | null;
  rrf_score: number;
  rerank_score: number | null;
  selected: boolean;
  dropped_by_budget: boolean;
  image_attached: boolean;
  image_url: string | null;
}

export interface RetrievalDebug {
  retrieval_mode: RetrievalMode;
  candidates_considered: number;
  chunks_selected: number;
  images_attached: number;
  candidates: RetrievalCandidateDebug[];
}

export interface TimingsMs {
  embed_ms: number;
  retrieve_ms: number;
  rerank_ms: number;
  ttft_ms: number;
  generate_ms: number;
  total_ms: number;
}

export interface UsageMetrics {
  embedding_tokens: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
}

export interface ChatTurn {
  id: string;
  question: string;
  answer: string;
  streaming: boolean;
  abstained: boolean;
  abstentionReason: string | null;
  error: string | null;
  requestId: string | null;
  retrievalMode: RetrievalMode;
  provider: string;
  model: string;
  sources: CitationItem[];
  citations: CitationItem[];
  retrievalDebug: RetrievalDebug | null;
  timings: TimingsMs | null;
  usage: UsageMetrics | null;
}
