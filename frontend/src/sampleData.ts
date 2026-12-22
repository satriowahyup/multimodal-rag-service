import type { ChatTurn, DocumentChunkItem, DocumentItem } from "./types";

/**
 * Local Sample Preview dataset derived strictly from the repository's own
 * deterministic benchmark corpus (`eval/datasets/build_corpus.py`).
 * Used ONLY when the user explicitly enters "Local Sample Preview" mode.
 */

const APAC_MARGIN_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 400" width="640" height="400">
  <rect width="640" height="400" fill="#ffffff"/>
  <text x="320" y="34" text-anchor="middle" font-family="Georgia, serif" font-size="18" font-weight="600" fill="#17171a">APAC Operating Margin (Q1 to Q4 2026)</text>
  <line x1="72" y1="330" x2="590" y2="330" stroke="#c5bdb0" stroke-width="1.5"/>
  <line x1="72" y1="68" x2="72" y2="330" stroke="#c5bdb0" stroke-width="1.5"/>
  <line x1="72" y1="265" x2="590" y2="265" stroke="#ece8df" stroke-dasharray="4 4"/>
  <line x1="72" y1="200" x2="590" y2="200" stroke="#ece8df" stroke-dasharray="4 4"/>
  <line x1="72" y1="135" x2="590" y2="135" stroke="#ece8df" stroke-dasharray="4 4"/>
  <text x="60" y="334" text-anchor="end" font-family="monospace" font-size="11" fill="#52525b">0%</text>
  <text x="60" y="269" text-anchor="end" font-family="monospace" font-size="11" fill="#52525b">10%</text>
  <text x="60" y="204" text-anchor="end" font-family="monospace" font-size="11" fill="#52525b">20%</text>
  <text x="60" y="139" text-anchor="end" font-family="monospace" font-size="11" fill="#52525b">30%</text>
  <rect x="115" y="249" width="76" height="81" fill="#1c4e80"/>
  <text x="153" y="240" text-anchor="middle" font-family="monospace" font-size="13" font-weight="700" fill="#17171a">12.4%</text>
  <text x="153" y="352" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#52525b">Q1</text>
  <rect x="235" y="207" width="76" height="123" fill="#1c4e80"/>
  <text x="273" y="198" text-anchor="middle" font-family="monospace" font-size="13" font-weight="700" fill="#17171a">18.9%</text>
  <text x="273" y="352" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#52525b">Q2</text>
  <rect x="355" y="169" width="76" height="161" fill="#b4432c"/>
  <text x="393" y="160" text-anchor="middle" font-family="monospace" font-size="13" font-weight="700" fill="#b4432c">24.8%</text>
  <text x="393" y="352" text-anchor="middle" font-family="sans-serif" font-size="12" font-weight="600" fill="#17171a">Q3</text>
  <rect x="475" y="154" width="76" height="176" fill="#1c4e80"/>
  <text x="513" y="145" text-anchor="middle" font-family="monospace" font-size="13" font-weight="700" fill="#17171a">27.1%</text>
  <text x="513" y="352" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#52525b">Q4</text>
  <text x="330" y="384" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#52525b">Sample Benchmark Asset: eval/datasets/build_corpus.py (Page 3)</text>
</svg>`;

export const SAMPLE_CHART_DATA_URL = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(
  APAC_MARGIN_SVG
)}`;

export const SAMPLE_DOCUMENTS: DocumentItem[] = [
  {
    id: "sample-doc-fin-001",
    tenant_id: "sample-preview",
    filename: "annual_financial_review.pdf",
    content_type: "application/pdf",
    file_size_bytes: 184230,
    sha256_hash: "8f4c12a9e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b",
    status: "indexed",
    deduplicated: false,
    page_count: 3,
    chunk_count: 3,
    modality_counts: { text: 1, table: 1, chart: 1 },
    metadata: { source: "eval_benchmark_corpus" },
    ingestion_meta: { parse_ms: 42.1, caption_ms: 310.4, embed_ms: 95.0 },
    error_message: null,
    created_at: "2026-12-12T08:00:00Z",
    updated_at: "2026-12-12T08:00:02Z",
    indexed_at: "2026-12-12T08:00:02Z",
  },
  {
    id: "sample-doc-rel-002",
    tenant_id: "sample-preview",
    filename: "cloud_reliability_report.pdf",
    content_type: "application/pdf",
    file_size_bytes: 152900,
    sha256_hash: "3b2d91f4a7c8201e6b3f0a98d120a45e6a871b23c94f561a02c88e71a93f1120",
    status: "indexed",
    deduplicated: true,
    page_count: 3,
    chunk_count: 2,
    modality_counts: { text: 1, table: 1, chart: 0 },
    metadata: { source: "eval_benchmark_corpus" },
    ingestion_meta: { parse_ms: 38.5, caption_ms: 280.0, embed_ms: 88.2 },
    error_message: null,
    created_at: "2026-12-12T08:02:00Z",
    updated_at: "2026-12-12T08:02:02Z",
    indexed_at: "2026-12-12T08:02:02Z",
  },
];

export const SAMPLE_CHUNKS_BY_DOC: Record<string, DocumentChunkItem[]> = {
  "sample-doc-fin-001": [
    {
      id: "sample-chunk-text-1",
      chunk_index: 0,
      modality: "text",
      page_number: 1,
      section_heading: "Annual Financial Review FY 2026",
      content:
        "Meridian Cloud Systems recognizes annual enterprise software subscriptions ratably over the 12-month contract term starting on provisioning date. Treasury policy mandates maintaining a minimum unrestricted liquidity buffer of $85 million, and R&D investment remained anchored at 22.5% of net revenue.",
      token_count: 58,
      asset_id: null,
      image_url: null,
      raw_metadata: { source: "sample_preview" },
    },
    {
      id: "sample-chunk-table-1",
      chunk_index: 1,
      modality: "table",
      page_number: 2,
      section_heading: "Quarterly SKU Revenue and Margin Table",
      content: [
        "| SKU Code | Region | Q3 Rev ($M) | Q4 Rev ($M) | YoY Growth |",
        "| --- | --- | --- | --- | --- |",
        "| SKU-FIN-101 | APAC | 42.5 | 49.2 | +28.4% |",
        "| SKU-FIN-204 | EMEA | 38.1 | 41.0 | +14.2% |",
        "| SKU-FIN-309 | AMER | 65.0 | 71.4 | +19.6% |",
        "| SKU-FIN-412 | LATAM | 11.8 | 14.9 | +31.5% |",
      ].join("\n"),
      token_count: 84,
      asset_id: null,
      image_url: null,
      raw_metadata: { row_count: 5, col_count: 5 },
    },
    {
      id: "sample-chunk-chart-1",
      chunk_index: 2,
      modality: "chart",
      page_number: 3,
      section_heading: "APAC Operating Margin Performance Chart",
      content:
        "Chart Type: Bar Chart | Title: APAC Operating Margin (Q1 to Q4 2026) | Data Points: Q1=12.4%, Q2=18.9%, Q3=24.8%, Q4=27.1% | Key Trends: Margin expanded steadily through Q4, rising 5.9 percentage points between Q2 and Q3.",
      token_count: 52,
      asset_id: "sample-asset-chart-1",
      image_url: SAMPLE_CHART_DATA_URL,
      raw_metadata: { width_px: 640, height_px: 400 },
    },
  ],
  "sample-doc-rel-002": [
    {
      id: "sample-chunk-rel-text-1",
      chunk_index: 0,
      modality: "text",
      page_number: 1,
      section_heading: "Failover and Multi-Region Disaster Recovery",
      content:
        "Production PostgreSQL 17 clusters replicate synchronously across three availability zones with an automated Recovery Point Objective (RPO) of zero seconds and a Recovery Time Objective (RTO) under 90 seconds. Chaos failover drills run on the second Tuesday of every month.",
      token_count: 51,
      asset_id: null,
      image_url: null,
      raw_metadata: { source: "sample_preview" },
    },
    {
      id: "sample-chunk-rel-table-1",
      chunk_index: 1,
      modality: "table",
      page_number: 2,
      section_heading: "Service Tier SLA and Incident Targets",
      content: [
        "| SLA Code | Service Tier | Uptime Target | Ack SLA | MTTR Cap |",
        "| --- | --- | --- | --- | --- |",
        "| SLA-CORE-01 | Query Gateway | 99.99% | 5 min | 30 min |",
        "| SLA-ING-02 | Ingestion Pipeline | 99.95% | 10 min | 60 min |",
        "| SLA-VDB-03 | pgvector Primary | 99.99% | 5 min | 20 min |",
      ].join("\n"),
      token_count: 72,
      asset_id: null,
      image_url: null,
      raw_metadata: { row_count: 4, col_count: 5 },
    },
  ],
};

export const SAMPLE_INITIAL_TURN: ChatTurn = {
  id: "sample-turn-1",
  question:
    "What was APAC operating margin in Q3 2026 on the chart, and how much revenue did SKU-FIN-101 generate in Q4?",
  answer:
    "According to the APAC Operating Margin bar chart, Q3 2026 operating margin reached 24.8% (up 5.9 percentage points from 18.9% in Q2, before peaking at 27.1% in Q4) [1]. In the Quarterly SKU Revenue table, APAC flagship SKU-FIN-101 generated $49.2M in Q4 revenue with +28.4% YoY growth [2].",
  streaming: false,
  abstained: false,
  abstentionReason: null,
  error: null,
  requestId: "sample-preview-req-001",
  retrievalMode: "hybrid_rerank",
  provider: "gemini",
  model: "gemini-4-hydrogen",
  sources: [
    {
      citation_index: 1,
      document_id: "sample-doc-fin-001",
      filename: "annual_financial_review.pdf",
      chunk_id: "sample-chunk-chart-1",
      page_number: 3,
      modality: "chart",
      section_heading: "APAC Operating Margin Performance Chart",
      excerpt:
        "Chart Type: Bar Chart | Title: APAC Operating Margin (Q1 to Q4 2026) | Data Points: Q1=12.4%, Q2=18.9%, Q3=24.8%, Q4=27.1%",
      image_url: SAMPLE_CHART_DATA_URL,
    },
    {
      citation_index: 2,
      document_id: "sample-doc-fin-001",
      filename: "annual_financial_review.pdf",
      chunk_id: "sample-chunk-table-1",
      page_number: 2,
      modality: "table",
      section_heading: "Quarterly SKU Revenue and Margin Table",
      excerpt: SAMPLE_CHUNKS_BY_DOC["sample-doc-fin-001"][1].content,
      image_url: null,
    },
  ],
  citations: [
    {
      citation_index: 1,
      document_id: "sample-doc-fin-001",
      filename: "annual_financial_review.pdf",
      chunk_id: "sample-chunk-chart-1",
      page_number: 3,
      modality: "chart",
      section_heading: "APAC Operating Margin Performance Chart",
      excerpt:
        "Chart Type: Bar Chart | Title: APAC Operating Margin (Q1 to Q4 2026) | Data Points: Q1=12.4%, Q2=18.9%, Q3=24.8%, Q4=27.1%",
      image_url: SAMPLE_CHART_DATA_URL,
    },
    {
      citation_index: 2,
      document_id: "sample-doc-fin-001",
      filename: "annual_financial_review.pdf",
      chunk_id: "sample-chunk-table-1",
      page_number: 2,
      modality: "table",
      section_heading: "Quarterly SKU Revenue and Margin Table",
      excerpt: SAMPLE_CHUNKS_BY_DOC["sample-doc-fin-001"][1].content,
      image_url: null,
    },
  ],
  retrievalDebug: {
    retrieval_mode: "hybrid_rerank",
    candidates_considered: 5,
    chunks_selected: 2,
    images_attached: 1,
    candidates: [
      {
        chunk_id: "sample-chunk-chart-1",
        document_id: "sample-doc-fin-001",
        filename: "annual_financial_review.pdf",
        page_number: 3,
        modality: "chart",
        section_heading: "APAC Operating Margin Performance Chart",
        vector_rank: 1,
        vector_score: 0.912,
        fts_rank: 2,
        fts_score: 0.448,
        rrf_score: 0.0325,
        rerank_score: 0.96,
        selected: true,
        dropped_by_budget: false,
        image_attached: true,
        image_url: SAMPLE_CHART_DATA_URL,
      },
      {
        chunk_id: "sample-chunk-table-1",
        document_id: "sample-doc-fin-001",
        filename: "annual_financial_review.pdf",
        page_number: 2,
        modality: "table",
        section_heading: "Quarterly SKU Revenue and Margin Table",
        vector_rank: 2,
        vector_score: 0.841,
        fts_rank: 1,
        fts_score: 0.712,
        rrf_score: 0.0325,
        rerank_score: 0.93,
        selected: true,
        dropped_by_budget: false,
        image_attached: false,
        image_url: null,
      },
      {
        chunk_id: "sample-chunk-text-1",
        document_id: "sample-doc-fin-001",
        filename: "annual_financial_review.pdf",
        page_number: 1,
        modality: "text",
        section_heading: "Annual Financial Review FY 2026",
        vector_rank: 3,
        vector_score: 0.624,
        fts_rank: 4,
        fts_score: 0.145,
        rrf_score: 0.0237,
        rerank_score: 0.31,
        selected: false,
        dropped_by_budget: false,
        image_attached: false,
        image_url: null,
      },
    ],
  },
  timings: {
    embed_ms: 68.4,
    retrieve_ms: 14.2,
    rerank_ms: 142.8,
    ttft_ms: 215.0,
    generate_ms: 520.6,
    total_ms: 746.0,
  },
  usage: {
    embedding_tokens: 22,
    input_tokens: 1180,
    output_tokens: 74,
    total_tokens: 1276,
    estimated_cost_usd: 0.002329,
  },
};
