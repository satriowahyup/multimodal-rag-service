<div align="center">

# Multimodal RAG Service

**Production-Grade Multimodal Document Intelligence & Visual Grounded RAG Platform**

[![CI](https://github.com/satriowahyup/multimodal-rag-service/actions/workflows/ci.yml/badge.svg)](https://github.com/satriowahyup/multimodal-rag-service/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Async-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL%2017-pgvector%20HNSW%20%2B%20GIN-4169E1?logo=postgresql&logoColor=white)
![React](https://img.shields.io/badge/React%2019-TypeScript%20%2B%20Vite-61DAFB?logo=react&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?logo=docker&logoColor=white)
![Ruff](https://img.shields.io/badge/Code%20Style-Ruff-D7FF64?logo=ruff&logoColor=black)

*Ingest mixed-format enterprise documents (`.pdf`, `.docx`, `.md`, `.txt`) across **Text**, **Intact Markdown Tables**, and **Charts/Diagrams**. Retrieve via single-CTE **PostgreSQL 17 Hybrid RRF + Reranking**, and stream **Visual Grounded** answers over SSE with clickable `[1]..[N]` citations linked to cropped chart PNGs.*

</div>

---

## Table of Contents

- [Why This Project](#why-this-project)
- [Key Engineering Highlights](#key-engineering-highlights)
- [System Architecture](#system-architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [API Reference & Examples](#api-reference--examples)
- [Multi-Provider AI Gateway](#multi-provider-ai-gateway)
- [Automated Evaluation Harness](#automated-evaluation-harness)
- [Testing, Quality Gates & CI/CD](#testing-quality-gates--cicd)

---

## Why This Project

Standard text-only RAG pipelines silently break on real enterprise documents: multi-column PDF tables get shredded into unreadable lines, financial charts and architecture diagrams are ignored completely, scanned pages return empty text, and naive vector search misses exact SKU/SLA identifiers or leaks data across tenants.

**Multimodal RAG Service** is architected from the ground up as a **zero-GPU-default, production-hardened** platform that solves these failure modes end-to-end:

1. **Preserves Document Structure:** Extracts intact GFM Markdown tables (deduplicated from body text), crops raster and clustered vector charts to standardized PNGs, filters out logos/icons/blank noise, and falls back to VLM transcription on scanned PDF pages.
2. **Retrieves Across Modalities in One Query:** Executes a single-CTE PostgreSQL 17 Hybrid Reciprocal Rank Fusion (dense `pgvector` HNSW + lexical `tsvector` GIN) strictly scoped by `tenant_id`, followed by Stage-2 LLM reranking, abstention checking, and token/image budget guards.
3. **Proves Every Claim Visually:** Streams answers over Server-Sent Events (SSE) with inline `[1]..[N]` citations that open the exact source text, Markdown table, or cropped PDF chart PNG inside an enterprise React 19 Workbench.

---

## Key Engineering Highlights

### 1. Multimodal Ingestion Pipeline (Zero-GPU Default)
- **Layout-Aware Parsers (`BaseDocumentParser`):** Supports `.pdf` (PyMuPDF), `.docx` (with pure-stdlib OOXML fallback), `.md`, and `.txt`.
- **Table Integrity & Deduplication:** Uses `page.find_tables()` to render intact GitHub-Flavored Markdown tables and strips overlapping table bounding boxes from the text stream to prevent duplicate chunking.
- **Visual Noise & Logo Filtering:** Automatically rejects icons smaller than `150x150px`, extreme aspect ratios, blank renders (`stddev < 3.0`), and repeated header/footer logos across pages; normalizes valid charts to PNG (`<= 1600px`).
- **Scanned-Page VLM Fallback:** Detects raster-heavy scanned pages (`< 30` chars and `>= 60%` raster area) and transcribes text and tables via VLM with a strict cost guardrail (`MAX_SCANNED_PAGES_PER_DOC=15`).
- **Content-Addressable Deduplication:** Computes SHA-256 hashes per `(tenant_id, sha256)` to avoid redundant re-ingestion and re-embedding.

### 2. Hybrid Retrieval, Reranking & Visual Grounding
- **Dual-Path `vector(1536)` Embeddings:** Supports native multimodal `[caption, PNG]` embeddings via `gemini-embedding-2` (`output_dimensionality=1536`, L2-normalized), with seamless 1536-dim text fallback for OpenAI-compatible and Ollama providers.
- **Single-CTE PostgreSQL 17 Hybrid RRF:** Fuses `vector_cosine_ops` HNSW similarity with `ts_rank_cd` GIN full-text search in a single SQL CTE, eliminating round-trip overhead and guaranteeing exact keyword recall (SKUs, error codes, financial metrics).
- **Stage-2 Reranking & Guardrails:** Applies `LLMReranker`, an **Abstention Guard** for unanswerable queries (preventing hallucinations), and a **Token Budget Guard** (`6,000` text tokens, max `3` chart PNGs, `<= 15 MB` inline payload).
- **Visual Grounded SSE Streaming:** Streams `retrieval -> token+ -> citations -> done` events in real time with `X-Accel-Buffering: no` and Nginx `proxy_buffering off`.

### 3. Multi-Provider AI Gateway & Resilience
- **3 Native Wire Protocols:**
  - **Google Gemini (`google-genai>=3.5.0`):** Interactions API with `http_options={"retry_options": {"attempts": 1}}` to avoid nested retry amplification.
  - **Anthropic Claude:** Native `/v1/messages` client with explicit HTTP `529 Overloaded` retry handling.
  - **OpenAI-Compatible:** Supports OpenAI, DeepSeek, Groq, and local Ollama (`/chat/completions` and `/embeddings`, API key optional for `localhost`).
- **Centralized Retry & Cost Tracking:** Unified exponential backoff with jitter (`resilience.py`) and per-request USD cost estimation (`pricing.py`).

### 4. Enterprise Security, Multi-Tenancy & Frontend Workbench
- **Hard Row-Level Multi-Tenancy:** Every document, chunk, Hybrid RRF query, and binary asset (`/v1/assets/{asset_id}`) is strictly isolated by `X-Tenant-ID`.
- **Optional Constant-Time Auth:** `X-API-Key` / `Bearer` token validation using `hmac.compare_digest` (auto-disabled when `API_KEYS` is empty for frictionless local demos).
- **React 19 + TypeScript Enterprise Workbench (`frontend/`):** Three-pane responsive workspace featuring drag-and-drop uploads with SHA-256 dedup badges, live ingestion polling, Document Modality Inspector, real-time SSE chat with clickable `[1]` visual citation lightbox, transparent Retrieval Debugger (RRF/vector/lexical scores), workspace tenant/API-key drawer, and Light/Dark theme support.

---

## System Architecture

```mermaid
flowchart LR
    UI["React 19 Workbench<br/>(Nginx, proxy_buffering off)"] --> API["FastAPI Async API"]
    API --> Guard["Optional X-API-Key +<br/>Hard X-Tenant-ID Isolation"]
    Guard --> Ingest["Async Ingestion Pipeline<br/>(PyMuPDF + Scanned VLM / DOCX / MD / TXT)"]
    Guard --> Query["Hybrid RRF + Reranker +<br/>Abstention & Token Budget Guards"]
    Ingest --> PG[("PostgreSQL 17 + pgvector<br/>(HNSW + tsvector GIN)")]
    Query --> PG
    Ingest --> Store["StorageBackend<br/>(Local / S3-ready tenant prefix)"]
    Query --> Store
    Ingest --> GW["Multi-Provider AI Gateway<br/>(Centralized Retry + Cost Tracker)"]
    Query --> GW
    GW --> Gemini["Google Gemini<br/>(google-genai >=3.5.0)"]
    GW --> Anthropic["Anthropic Claude<br/>(/v1/messages + HTTP 529 retry)"]
    GW --> OpenAI["OpenAI-Compatible<br/>(OpenAI / DeepSeek / Groq / Ollama)"]
```

### Query & Visual Grounding Flow

```mermaid
sequenceDiagram
    participant U as React 19 Workbench
    participant A as FastAPI (/v1/query/stream)
    participant DB as PostgreSQL 17 (pgvector + GIN)
    participant GW as Multi-Provider AI Gateway

    U->>A: POST /v1/query/stream (X-Tenant-ID, query)
    A->>GW: Embed query (1536-dim vector)
    A->>DB: Single-CTE Hybrid RRF (HNSW + tsvector, tenant-scoped)
    DB-->>A: Top-K candidate chunks (text, table, chart)
    A->>GW: Stage-2 LLMReranker
    A->>A: Abstention Guard + Token/Image Budget Guard
    A-->>U: SSE event: retrieval (ranked debug scores)
    A->>GW: Multimodal Generation (text + tables + cropped chart PNGs)
    loop Token Stream
        GW-->>A: Delta tokens
        A-->>U: SSE event: token
    end
    A-->>U: SSE event: citations ([1]..[N] + asset_id links)
    A-->>U: SSE event: done (latency_ms, usage, estimated_cost_usd)
```

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Backend API** | Python 3.12 / 3.14, FastAPI (Async), Pydantic v2, Uvicorn, Structured JSON Logging (`structlog`-style context) |
| **Database & Search** | PostgreSQL 17, `pgvector` (`vector(1536)` HNSW index), `tsvector` GIN full-text index, SQLAlchemy 2.0 Async, Alembic Async |
| **Multimodal Parsing** | PyMuPDF (`pymupdf`), Pillow, `tiktoken`, DOCX OOXML parser, VLM scanned-page transcription |
| **AI Gateway** | `google-genai>=3.5.0`, `httpx` Async (Anthropic `/v1/messages`, OpenAI-compatible `/chat/completions` & `/embeddings`) |
| **Frontend Workbench** | React 19, TypeScript 5, Vite, Custom Enterprise CSS Design System (Light/Dark), Nginx reverse proxy |
| **Testing & CI/CD** | `pytest`, `pytest-asyncio`, `pytest-cov` (`>= 85%` gate), `ruff`, Docker Compose, GitHub Actions (Python 3.12 + 3.14 + pgvector17) |

---

## Project Structure

```text
multimodal-rag-service/
├── .github/
│   └── workflows/
│       └── ci.yml                          # GitHub Actions CI: Backend (Py 3.12 & 3.14 + pgvector17) & Frontend
├── alembic/
│   ├── env.py                              # Async Alembic migration runner
│   └── versions/
│       ├── 0001_initial_schema.py          # documents, document_chunks, pgvector HNSW & GIN indexes
│       └── 0002_multimodal_metadata_columns.py
├── eval/
│   ├── datasets/
│   │   ├── build_corpus.py                 # Deterministic 3-PDF multimodal corpus generator (text, tables, charts)
│   │   └── golden_qa.json                  # 35 curated Golden QA pairs (text, table, chart, negative controls)
│   ├── metrics.py                          # Recall@5, MRR, Faithfulness, Relevance, Citation & Abstention metrics
│   └── runner.py                           # CLI harness (`uv run eval`) comparing vector, hybrid RRF, & rerank
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── AuthenticatedImage.tsx      # Tenant/API-key aware chart PNG loader with lightbox preview
│   │   │   ├── ChatWorkbench.tsx           # Real-time SSE streaming chat with clickable [1]..[N] citations
│   │   │   ├── DocumentLibraryPanel.tsx    # Drag-and-drop upload, SHA-256 dedup badges, modality inspector
│   │   │   ├── EvidenceDebuggerPanel.tsx   # Transparent RRF / vector / lexical / rerank score breakdown
│   │   │   ├── MarkdownTable.tsx           # Structured GFM table renderer for citations & answers
│   │   │   ├── SettingsDrawer.tsx          # Workspace X-Tenant-ID, X-API-Key, retrieval mode & theme controls
│   │   │   └── Icons.tsx                   # Crisp inline SVG icon set
│   │   ├── App.tsx                         # Main 3-pane enterprise workspace layout
│   │   ├── api.ts                          # Typed REST + SSE streaming client
│   │   ├── sampleData.ts                   # Sample prompts & empty-state guidance
│   │   ├── styles.css                      # Enterprise design tokens (Light/Dark themes, responsive layout)
│   │   └── types.ts                        # Shared TypeScript API & domain contracts
│   ├── Dockerfile                          # Multi-stage Node 22 build -> Nginx runtime
│   └── nginx.conf                          # SPA routing + SSE reverse proxy (`proxy_buffering off`)
├── src/multimodal_rag_service/
│   ├── api/
│   │   ├── assets.py                       # Tenant-isolated binary chart PNG serving (`/v1/assets/{asset_id}`)
│   │   ├── deps.py                         # FastAPI dependency injection (DB session, providers, services)
│   │   ├── documents.py                    # Upload, list, detail, chunk modality filter, delete endpoints
│   │   ├── health.py                       # Deep health check (PostgreSQL, pgvector extension, storage)
│   │   ├── query.py                        # Sync `/v1/query` and SSE streaming `/v1/query/stream`
│   │   └── security.py                     # Constant-time API key guard & strict X-Tenant-ID enforcement
│   ├── db/
│   │   ├── models.py                       # SQLAlchemy 2.0 ORM models (Document, DocumentChunk, Asset)
│   │   ├── repositories.py                 # Single-CTE Hybrid RRF SQL & tenant-scoped CRUD queries
│   │   └── session.py                      # Async SQLAlchemy engine & session factory
│   ├── ingestion/
│   │   ├── parsers/
│   │   │   ├── base.py                     # BaseDocumentParser protocol & normalized element dataclasses
│   │   │   ├── pymupdf.py                  # Layout-aware PDF parser (tables, charts, scanned-page detection)
│   │   │   ├── docx.py                     # DOCX parser with pure-stdlib OOXML fallback
│   │   │   ├── markdown.py                 # Heading-aware Markdown parser
│   │   │   └── text.py                     # Plain-text parser
│   │   ├── captioner.py                    # VLM chart captioning & scanned-page Markdown transcription
│   │   ├── chunker.py                      # Heading-boundary aware token chunker (`tiktoken` + fallback)
│   │   ├── pipeline.py                     # Async ingestion orchestrator (dedup, parse, filter, embed, store)
│   │   └── visual_filter.py                # Icon/aspect/blank-crop rejection & cross-page logo deduplication
│   ├── providers/
│   │   ├── base.py                         # Unified LLMProvider & EmbeddingProvider interfaces
│   │   ├── factory.py                      # Config-driven provider registry & instantiation
│   │   ├── gemini.py                       # Google Gemini Interactions API + multimodal embedding client
│   │   ├── anthropic.py                    # Anthropic Claude `/v1/messages` client with HTTP 529 retry
│   │   ├── openai_compat.py                # OpenAI / DeepSeek / Groq / local Ollama client
│   │   ├── pricing.py                      # Token-to-USD cost estimator across providers
│   │   └── resilience.py                   # Centralized retry with exponential backoff & jitter
│   ├── rag/
│   │   ├── budget.py                       # Token & inline chart image payload budget guard
│   │   ├── citations.py                    # Inline `[1]..[N]` citation extraction & validation
│   │   ├── reranker.py                     # Stage-2 LLM reranker & abstention threshold logic
│   │   ├── retriever.py                    # Vector-only, Hybrid RRF, and Hybrid + Rerank orchestration
│   │   └── service.py                      # End-to-end RAG & SSE streaming service
│   ├── schemas/                            # Pydantic v2 request/response DTOs
│   ├── storage/                            # StorageBackend abstraction & tenant-prefixed local filesystem store
│   ├── config.py                           # Pydantic Settings environment configuration
│   ├── exceptions.py                       # Structured domain & HTTP exception hierarchy
│   ├── logging.py                          # Request-correlated JSON logging
│   └── main.py                             # FastAPI application entrypoint & lifespan hooks
├── tests/
│   ├── fixtures/builders.py                # Synthetic PDF/DOCX/MD/TXT fixture builders
│   ├── integration/                        # Real PostgreSQL 17 + pgvector SQL, constraints, health & E2E tests
│   └── unit/                               # 18 unit test modules covering parsers, providers, RAG, API & security
├── Dockerfile                              # Multi-stage Python production image (`uv`)
├── docker-compose.yml                      # Full stack: PostgreSQL 17 + pgvector, FastAPI API, React Nginx UI
├── pyproject.toml                          # Dependencies, ruff config, pytest/coverage & `eval` script entrypoint
└── .env.example                            # Documented environment variable template
```

---

## Quick Start

### Option A: Full-Stack Docker Compose (Recommended)

```bash
git clone https://github.com/satriowahyup/multimodal-rag-service.git
cd multimodal-rag-service
cp .env.example .env
# Add GEMINI_API_KEY (or ANTHROPIC_API_KEY / OPENAI_API_KEY) in .env
docker compose up --build
```

| Service | URL |
|---|---|
| **React 19 Workbench** | `http://localhost:3000` |
| **FastAPI Interactive OpenAPI Docs** | `http://localhost:8000/docs` |
| **Health & Readiness Endpoint** | `http://localhost:8000/health` |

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

---

## API Reference & Examples

| Method | Endpoint | Description | Scope |
|---|---|---|---|
| `GET` | `/health` | Verifies API, PostgreSQL, `pgvector` extension, and storage backend | Public |
| `POST` | `/v1/documents` | Uploads & indexes `.pdf`, `.docx`, `.md`, `.txt` with SHA-256 deduplication | `X-Tenant-ID` |
| `GET` | `/v1/documents` | Lists tenant documents with ingestion status and modality counts | `X-Tenant-ID` |
| `GET` | `/v1/documents/{id}` | Retrieves document metadata, status, and ingestion metrics | `X-Tenant-ID` |
| `GET` | `/v1/documents/{id}/chunks` | Inspects indexed chunks filtered by `modality=text\|table\|chart` | `X-Tenant-ID` |
| `DELETE` | `/v1/documents/{id}` | Cascades deletion across chunks, vectors, and stored chart assets | `X-Tenant-ID` |
| `GET` | `/v1/assets/{asset_id}` | Streams tenant-isolated cropped chart PNGs with cache headers | `X-Tenant-ID` |
| `POST` | `/v1/query` | Synchronous Visual Grounded RAG query (`vector`, `hybrid`, `hybrid_rerank`) | `X-Tenant-ID` |
| `POST` | `/v1/query/stream` | Real-time SSE streaming (`retrieval -> token+ -> citations -> done`) | `X-Tenant-ID` |

### `curl` Quick Examples

```bash
# 1. Check service, PostgreSQL, pgvector, and storage health
curl -s http://localhost:8000/health | jq

# 2. Upload a multimodal PDF (tenant-isolated, SHA-256 deduplicated)
curl -s -X POST http://localhost:8000/v1/documents \
  -H "X-Tenant-ID: acme" \
  -F "file=@./sample.pdf" \
  -F 'metadata={"department":"finance","year":2026}' | jq

# 3. Inspect indexed chunks filtered by modality (text | table | chart)
curl -s "http://localhost:8000/v1/documents/<DOCUMENT_ID>/chunks?modality=chart" \
  -H "X-Tenant-ID: acme" | jq

# 4. Run a synchronous Visual Grounded Hybrid + Rerank query
curl -s -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: acme" \
  -d '{
    "query": "What was the APAC operating margin in Q3 2026?",
    "retrieval_mode": "hybrid_rerank",
    "include_debug": true
  }' | jq

# 5. Stream Server-Sent Events (retrieval -> token+ -> citations -> done)
curl -N -X POST http://localhost:8000/v1/query/stream \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: acme" \
  -d '{
    "query": "Summarize SKU-FIN-101 Q4 revenue and APAC margin trends.",
    "retrieval_mode": "hybrid_rerank"
  }'
```

---

## Multi-Provider AI Gateway

Switch LLM, VLM captioner, reranker, and embedding providers cleanly via `.env` (see [.env.example](.env.example)):

| Provider | Required Environment Variables | Default Models |
|---|---|---|
| `gemini` *(default)* | `GEMINI_API_KEY` | LLM: `gemini-4-hydrogen`, Caption/Rerank: `gemini-3.5-flash-lite`, Embed: `gemini-embedding-2` |
| `anthropic` | `ANTHROPIC_API_KEY` | LLM: `claude-sonnet-4-6` (pair with Gemini or OpenAI-compatible embedder) |
| `openai_compatible` | `OPENAI_API_KEY` *(optional for `localhost` Ollama)*, `OPENAI_BASE_URL` | LLM: `gpt-4o-mini` or `ollama/llama3.2`, Embed: `text-embedding-3-small` |

---

## Automated Evaluation Harness

The built-in evaluation suite (`eval/runner.py`) builds 3 deterministic multimodal enterprise PDFs (policy text, SKU/SLA Markdown tables, and matplotlib charts) and evaluates **35 curated Golden QA pairs** (`10` text-only, `10` table-only, `10` chart-only, `5` unanswerable negative controls) across three retrieval architectures:

```bash
# Offline deterministic dry-run (runs in CI with zero external API keys)
uv run eval --dry-run --mode all --output eval/reports/latest.json --markdown eval/reports/latest.md

# Live benchmark against a running API server with real provider credentials
uv run eval --mode all --api-url http://localhost:8000 --output eval/reports/live.json --markdown eval/reports/live.md
```

### Deterministic `--dry-run` Benchmark Results (3-PDF Multimodal Corpus)

| System Variant | Category | Recall@5 | MRR | Faithfulness | Answer Relevance | Citation Acc | Abstention Acc | p95 Latency (ms) | Avg Cost ($) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vector_only` | overall | 1.000 | 0.776 | 1.000 | 0.783 | 1.000 | 0.600 | 280.0 | $0.00040 |
| `hybrid_rrf` | overall | 1.000 | 0.983 | 1.000 | 0.783 | 1.000 | 0.600 | 310.0 | $0.00040 |
| `multimodal_hybrid_rerank` | overall | 1.000 | 1.000 | 1.000 | 0.783 | 1.000 | 0.600 | 490.0 | $0.00130 |

*Note: Metrics above come directly from `uv run eval --dry-run --mode all` over the parsed 3-PDF benchmark corpus (offline simulation). Run without `--dry-run` against a live database and provider credentials to measure real model latency, LLM-as-a-Judge scores, and USD cost.*

---

## Testing, Quality Gates & CI/CD

Every push and pull request is validated automatically in [GitHub Actions](.github/workflows/ci.yml) across a **Python 3.12 & 3.14 matrix** backed by a live `pgvector/pgvector:pg17` container plus a dedicated **React 19 + TypeScript + Vite** build job:

- **Static Analysis & Formatting:** `ruff check .` and `ruff format --check .`
- **Database Migration Safety:** Alembic round-trip verification (`upgrade head` -> `downgrade base` -> `upgrade head`)
- **Automated Test Suite & Coverage Gate:** Unit tests + real PostgreSQL 17 integration tests enforcing **`>= 85%` coverage**
- **Evaluation Harness Sanity Check:** Offline `uv run eval --dry-run`
- **Frontend Build Verification:** `tsc --noEmit` and production `vite build`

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
