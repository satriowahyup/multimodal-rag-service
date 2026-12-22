# Multimodal RAG Service

Production Multimodal RAG & Document Intelligence service built with **FastAPI (Async)**, **PostgreSQL 17 + `pgvector`**, **SQLAlchemy 2.0 LTS**, **Alembic Async**, **`google-genai>=3.5.0`**, and a **React 19 + TypeScript + Tailwind CSS Workbench**.

It ingests mixed-format enterprise documents (`.pdf`, `.docx`, `.md`, `.txt`) across **Text**, **Intact Markdown Tables**, and **Charts/Diagrams**, runs single-CTE **Hybrid RRF (Dense Vector HNSW + Lexical `tsvector` GIN) + Reranking**, and streams **Visual Grounded** answers over Server-Sent Events (SSE) with inline `[1]..[N]` citations linked to original cropped PDF chart PNGs.

## Architecture Overview

```mermaid
flowchart LR
    UI["React 19 Workbench (Nginx, proxy_buffering off)"] --> API["FastAPI Async API"]
    API --> Guard["Optional X-API-Key + Hard X-Tenant-ID Isolation"]
    Guard --> Ingest["Async Ingestion Pipeline (PyMuPDF + Scanned VLM Fallback / DOCX / MD / TXT)"]
    Guard --> Query["Hybrid RRF + Reranker + Abstention & Token Budget Guards"]
    Ingest --> PG[("PostgreSQL 17 + pgvector (HNSW + GIN)")]
    Query --> PG
    Ingest --> Store["StorageBackend (Local / S3-ready tenant prefix)"]
    Query --> Store
    Ingest --> GW["Multi-Provider AI Gateway + Centralized Retry/Jitter"]
    Query --> GW
    GW --> Gemini["Google Gemini (google-genai >=3.5.0)"]
    GW --> Anthropic["Anthropic Claude (/v1/messages + HTTP 529 retry)"]
    GW --> OpenAI["OpenAI-Compatible (OpenAI / DeepSeek / Groq / Ollama)"]
```

## Core Capabilities

- **Multimodal Document Parsing (Zero-GPU Default):** Layout-aware PyMuPDF PDF extraction (headings, intact `find_tables()` GFM Markdown tables without text-stream duplication, raster and clustered vector chart crops), plus DOCX, Markdown, and plain-text parsers behind `BaseDocumentParser`.
- **Visual Noise Filtering & Logo Deduplication:** Rejects icons below `150x150px`, extreme aspect ratios, blank crops (`stddev < 3.0`), and logos repeated across multiple pages; standardizes charts to PNG (`<= 1600px`).
- **Zero-GPU Scanned-Page VLM Fallback:** Detects raster-only scanned PDF pages (`< 30` chars and `>= 60%` raster coverage) and transcribes them into Markdown text/tables via VLM with a strict cost guard (`MAX_SCANNED_PAGES_PER_DOC=15`).
- **Dual-Path `vector(1536)` Embeddings:** Native multimodal aggregated `[caption, PNG]` embedding via `gemini-embedding-2` (`output_dimensionality=1536`, L2-normalized), with automatic 1536-dim text fallback for OpenAI-compatible/Ollama providers.
- **Single-CTE PostgreSQL 17 Hybrid RRF + Reranking:** Combines `vector_cosine_ops` HNSW with `ts_rank_cd` GIN full-text search in one SQL CTE strictly scoped to `documents.tenant_id = :tenant_id`, followed by Stage-2 `LLMReranker`, **Abstention Guard**, and **Token Budget Guard** (`6,000` text tokens, max `3` chart PNGs, `<= 15 MB` inline payload).
- **Multi-Provider AI Gateway (3 Wire Protocols):** Google Gemini Interactions API (`http_options={"retry_options": {"attempts": 1}}` to prevent nested retry amplification), Anthropic Messages API (explicit HTTP `529` retry), and OpenAI-compatible (`/chat/completions` & `/embeddings`, supporting local Ollama without an API key).
- **Hard Multi-Tenancy & Optional Auth:** Constant-time `X-API-Key` / `Bearer` guard (disabled automatically when `API_KEYS` is empty for local demos) and strict row-level `X-Tenant-ID` isolation across documents, Hybrid RRF retrieval, and `/v1/assets/{asset_id}`.
- **Enterprise Frontend Workbench (`frontend/`):** Drag-and-drop upload with SHA-256 deduplication badges, live status polling, Document Modality Inspector, real-time SSE chat with clickable `[1]` visual citation lightbox, transparent Retrieval Debugger, workspace tenant/API-key drawer, and Light/Dark theme toggle.

## Quick Start

### Option A: Full-Stack Docker Compose

```bash
cp .env.example .env
# Add GEMINI_API_KEY (or ANTHROPIC_API_KEY / OPENAI_API_KEY) in .env
docker compose up --build
```

- Frontend Workbench: `http://localhost:3000`
- Backend API & OpenAPI Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

### Option B: Local Development (`uv` + Node 22)

```bash
# 1. Start PostgreSQL 17 + pgvector
docker compose up -d postgres

# 2. Install backend dependencies and run Alembic migrations
cp .env.example .env
uv sync --dev
uv run alembic upgrade head

# 3. Start FastAPI backend
uv run uvicorn multimodal_rag_service.main:app --reload --port 8000

# 4. Start React 19 Workbench (separate terminal)
cd frontend
npm install
npm run dev
```

## API Usage Examples (`curl`)

```bash
# Check service, PostgreSQL, pgvector, and storage health
curl -s http://localhost:8000/health | jq

# Upload a multimodal PDF (tenant-isolated, SHA-256 deduplicated)
curl -s -X POST http://localhost:8000/v1/documents \
  -H "X-Tenant-ID: acme" \
  -F "file=@./sample.pdf" \
  -F 'metadata={"department":"finance","year":2026}' | jq

# Inspect indexed chunks filtered by modality (text | table | chart)
curl -s "http://localhost:8000/v1/documents/<DOCUMENT_ID>/chunks?modality=chart" \
  -H "X-Tenant-ID: acme" | jq

# Run a synchronous Visual Grounded Hybrid + Rerank query
curl -s -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: acme" \
  -d '{
    "query": "What was the APAC operating margin in Q3 2026?",
    "retrieval_mode": "hybrid_rerank",
    "include_debug": true
  }' | jq

# Stream Server-Sent Events (retrieval -> token+ -> citations -> done)
curl -N -X POST http://localhost:8000/v1/query/stream \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: acme" \
  -d '{
    "query": "Summarize SKU-FIN-101 Q4 revenue and APAC margin trends.",
    "retrieval_mode": "hybrid_rerank"
  }'
```

## Multi-Provider Configuration

Configure providers via `.env` (see [.env.example](.env.example)):

| Provider | Required Environment Variables | Default Models |
|---|---|---|
| `gemini` (default) | `GEMINI_API_KEY` | LLM: `gemini-4-hydrogen`, Caption/Rerank: `gemini-3.5-flash-lite`, Embed: `gemini-embedding-2` |
| `anthropic` | `ANTHROPIC_API_KEY` | LLM: `claude-sonnet-4-6` (pair with Gemini or OpenAI-compatible embedder) |
| `openai_compatible` | `OPENAI_API_KEY` (optional for `localhost` Ollama), `OPENAI_BASE_URL` | LLM: `gpt-4o-mini` or `ollama/llama3.2`, Embed: `text-embedding-3-small` |

## Automated Multimodal RAG Evaluation Harness (`uv run eval`)

The benchmark harness (`eval/runner.py`) builds 3 deterministic multimodal enterprise PDFs (text policies, SKU/SLA tables, and matplotlib charts) and evaluates 35 curated Golden QA pairs (`10` text-only, `10` table-only, `10` chart-only, `5` unanswerable negative controls) across three architectures:

```bash
# Offline deterministic dry-run (used in CI, zero external API keys required)
uv run eval --dry-run --mode all --output eval/reports/latest.json --markdown eval/reports/latest.md

# Live benchmark against a running API server with real LLM/embedding credentials
uv run eval --mode all --api-url http://localhost:8000 --output eval/reports/live.json --markdown eval/reports/live.md
```

### Latest Deterministic `--dry-run` Output (Offline Simulation Over Parsed Benchmark Corpus)

| System Variant | Category | Recall@5 | MRR | Faithfulness | Answer Relevance | Citation Acc | Abstention Acc | p95 Latency (ms) | Avg Cost ($) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vector_only` | overall | 1.000 | 0.776 | 1.000 | 0.783 | 1.000 | 0.600 | 280.0 | $0.00040 |
| `hybrid_rrf` | overall | 1.000 | 0.983 | 1.000 | 0.783 | 1.000 | 0.600 | 310.0 | $0.00040 |
| `multimodal_hybrid_rerank` | overall | 1.000 | 1.000 | 1.000 | 0.783 | 1.000 | 0.600 | 490.0 | $0.00130 |

*Note: Numbers above are recorded directly from `eval --dry-run --mode all` on the parsed 3-PDF benchmark corpus (offline simulation). Run without `--dry-run` against a live database and provider credentials to measure real model latency, LLM-as-a-Judge scores, and USD cost.*

## Testing & Quality Gates

```bash
# Lint & format verification
uv run ruff check .
uv run ruff format --check .

# Backend unit & PostgreSQL 17 integration suite (>= 85% coverage gate)
TEST_DATABASE_URL=postgresql+asyncpg://rag_user:rag_password@localhost:5432/multimodal_rag \
  uv run pytest -v --cov=multimodal_rag_service --cov-fail-under=85

# Frontend typecheck & production bundle
cd frontend && npx tsc --noEmit && npm run build
```
