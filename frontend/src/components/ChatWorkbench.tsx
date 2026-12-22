import { Fragment, useState } from "react";
import type { ChatTurn, CitationItem, RetrievalMode } from "../types";
import { CopyIcon } from "./Icons";

interface ChatWorkbenchProps {
  turns: ChatTurn[];
  sampleMode: boolean;
  isStreaming: boolean;
  retrievalMode: RetrievalMode;
  provider: string;
  model: string;
  scopedDocCount: number;
  activeCitationKey: string | null;
  onRetrievalModeChange: (mode: RetrievalMode) => void;
  onProviderChange: (provider: string) => void;
  onModelChange: (model: string) => void;
  onSubmitQuery: (query: string) => void;
  onCancelStream: () => void;
  onClearTurns: () => void;
  onEnterSampleMode: () => void;
  onSelectCitation: (turnId: string, citation: CitationItem) => void;
  onInspectTurnDebug: (turnId: string) => void;
}

const MODE_OPTIONS: { value: RetrievalMode; shortLabel: string; hint: string }[] = [
  { value: "hybrid_rerank", shortLabel: "Hybrid + Rerank", hint: "HNSW + GIN + Visual PNGs" },
  { value: "hybrid", shortLabel: "Hybrid RRF", hint: "Dense + Lexical RRF" },
  { value: "vector_only", shortLabel: "Vector-Only", hint: "pgvector HNSW cosine" },
  { value: "fts_only", shortLabel: "FTS-Only", hint: "PostgreSQL tsvector GIN" },
];

const PROVIDER_DEFAULTS: Record<string, string> = {
  gemini: "gemini-4-hydrogen",
  anthropic: "claude-sonnet-4-6",
  openai_compatible: "gpt-4o-mini",
};

const STARTER_PROMPTS = [
  {
    modality: "Chart + Table",
    prompt:
      "What was APAC operating margin in Q3 2026 on the chart, and how much revenue did SKU-FIN-101 generate in Q4?",
  },
  {
    modality: "Table Exact Code",
    prompt: "What are the uptime target and MTTR cap for SLA-VDB-03 (pgvector Primary)?",
  },
  {
    modality: "Policy Text",
    prompt: "Summarize the PostgreSQL 17 RPO, RTO, and chaos failover drill schedule.",
  },
];

function renderAnswerWithCitations(
  turn: ChatTurn,
  activeCitationKey: string | null,
  onSelectCitation: (turnId: string, citation: CitationItem) => void
) {
  const citationMap = new Map<number, CitationItem>();
  for (const c of turn.citations) {
    citationMap.set(c.citation_index, c);
  }
  for (const s of turn.sources) {
    if (!citationMap.has(s.citation_index)) {
      citationMap.set(s.citation_index, s);
    }
  }

  const segments = turn.answer.split(/(\[\d+\])/g);
  return segments.map((segment, idx) => {
    const match = /^\[(\d+)\]$/.exec(segment);
    if (!match) {
      return <Fragment key={idx}>{segment}</Fragment>;
    }
    const num = Number(match[1]);
    const citation = citationMap.get(num);
    if (!citation) {
      return <Fragment key={idx}>{segment}</Fragment>;
    }
    const key = `${turn.id}:${citation.citation_index}`;
    const isActive = activeCitationKey === key;
    return (
      <button
        key={idx}
        type="button"
        data-active={isActive ? "true" : "false"}
        onClick={() => onSelectCitation(turn.id, citation)}
        className="citation-seal mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 text-[11px] font-semibold align-baseline"
        aria-label={`Inspect citation ${num} from ${citation.filename} page ${citation.page_number ?? 1}`}
      >
        [{num}]
      </button>
    );
  });
}

export function ChatWorkbench({
  turns,
  sampleMode,
  isStreaming,
  retrievalMode,
  provider,
  model,
  scopedDocCount,
  activeCitationKey,
  onRetrievalModeChange,
  onProviderChange,
  onModelChange,
  onSubmitQuery,
  onCancelStream,
  onClearTurns,
  onEnterSampleMode,
  onSelectCitation,
  onInspectTurnDebug,
}: ChatWorkbenchProps) {
  const [draft, setDraft] = useState("");
  const [validationError, setValidationError] = useState<string | null>(null);
  const [copiedTurnId, setCopiedTurnId] = useState<string | null>(null);
  const [showModelControls, setShowModelControls] = useState(false);

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    const cleaned = draft.trim();
    if (!cleaned) {
      setValidationError("Enter a question grounded in your indexed documents.");
      return;
    }
    setValidationError(null);
    setDraft("");
    onSubmitQuery(cleaned);
  };

  const handleCopy = async (turn: ChatTurn) => {
    try {
      await navigator.clipboard.writeText(turn.answer);
      setCopiedTurnId(turn.id);
      window.setTimeout(() => setCopiedTurnId((prev) => (prev === turn.id ? null : prev)), 1800);
    } catch {
      // Clipboard API unavailable in insecure context
    }
  };

  const activeModeMeta =
    MODE_OPTIONS.find((m) => m.value === retrievalMode) ?? MODE_OPTIONS[0];

  return (
    <section
      aria-label="Visual Grounded Query Stream"
      className="flex h-full flex-col overflow-hidden"
    >
      {/* Compact Enterprise Retrieval & Model Instrument Strip */}
      <div
        className="border-b px-4 py-2.5 space-y-2.5"
        style={{
          borderColor: "var(--border-hairline)",
          backgroundColor: "var(--bg-surface)",
        }}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div
            role="radiogroup"
            aria-label="Retrieval Architecture"
            className="grid w-full grid-cols-2 gap-1 rounded-md p-1 sm:w-auto sm:grid-cols-4"
            style={{ backgroundColor: "var(--bg-rail)" }}
          >
            {MODE_OPTIONS.map((opt) => {
              const active = retrievalMode === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  onClick={() => onRetrievalModeChange(opt.value)}
                  className="min-h-[34px] rounded px-2.5 py-1 text-[11px] font-semibold whitespace-nowrap transition-colors"
                  style={{
                    backgroundColor: active ? "var(--bg-surface)" : "transparent",
                    color: active ? "var(--accent)" : "var(--text-muted)",
                    boxShadow: active ? "var(--shadow-card)" : "none",
                  }}
                  title={opt.hint}
                >
                  {opt.shortLabel}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setShowModelControls((prev) => !prev)}
              aria-expanded={showModelControls}
              className="btn-secondary min-h-[36px] rounded px-2.5 text-[11px] font-medium"
            >
              <span className="font-telemetry">{provider}</span> /{" "}
              <span className="font-telemetry font-semibold">{model}</span>
            </button>
            {turns.length > 0 && (
              <button
                type="button"
                onClick={onClearTurns}
                className="btn-ghost min-h-[36px] rounded px-2 text-xs font-medium"
              >
                Clear
              </button>
            )}
          </div>
        </div>

        {showModelControls && (
          <div
            className="grid grid-cols-1 gap-2.5 border-t pt-2.5 sm:grid-cols-2"
            style={{ borderColor: "var(--border-hairline)" }}
          >
            <div>
              <label
                htmlFor="provider-select"
                className="mb-1 block text-[11px] font-semibold"
                style={{ color: "var(--text-muted)" }}
              >
                LLM Wire Protocol
              </label>
              <select
                id="provider-select"
                value={provider}
                onChange={(e) => {
                  const next = e.target.value;
                  onProviderChange(next);
                  if (PROVIDER_DEFAULTS[next]) {
                    onModelChange(PROVIDER_DEFAULTS[next]);
                  }
                }}
                className="workbench-surface min-h-[40px] w-full rounded border px-2.5 text-xs font-medium"
              >
                <option value="gemini">Google Gemini (Interactions API)</option>
                <option value="anthropic">Anthropic Claude (Messages API)</option>
                <option value="openai_compatible">OpenAI-Compatible (OpenAI / Ollama)</option>
              </select>
            </div>
            <div>
              <label
                htmlFor="model-input"
                className="mb-1 block text-[11px] font-semibold"
                style={{ color: "var(--text-muted)" }}
              >
                Model Identifier
              </label>
              <input
                id="model-input"
                type="text"
                value={model}
                onChange={(e) => onModelChange(e.target.value)}
                placeholder="gemini-4-hydrogen"
                className="workbench-surface font-telemetry min-h-[40px] w-full rounded border px-2.5 text-xs"
              />
            </div>
          </div>
        )}
      </div>

      {/* Main Grounded Conversation Thread */}
      <div className="flex-1 space-y-5 overflow-y-auto px-4 py-5 sm:px-7">
        {turns.length === 0 && (
          <div className="mx-auto max-w-2xl py-6 sm:py-10">
            <p
              className="font-telemetry text-[11px] font-semibold uppercase tracking-wider"
              style={{ color: "var(--accent)" }}
            >
              {activeModeMeta.shortLabel} | {activeModeMeta.hint}
            </p>
            <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
              Ask across text, tables, and charts with visual proof.
            </h1>
            <p className="mt-3 text-sm leading-relaxed" style={{ color: "var(--text-muted)" }}>
              Answers stream over Server-Sent Events, bind every claim to numbered page citations,
              pass cropped chart PNGs directly to the vision model, and abstain when evidence falls
              below threshold.
            </p>

            <div className="mt-6 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <p className="text-xs font-semibold">Try a multimodal prompt</p>
                {!sampleMode && (
                  <button
                    type="button"
                    onClick={onEnterSampleMode}
                    className="text-xs font-semibold underline underline-offset-2"
                    style={{ color: "var(--accent)" }}
                  >
                    Or open Local Sample Preview
                  </button>
                )}
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                {STARTER_PROMPTS.map((item) => (
                  <button
                    key={item.modality}
                    type="button"
                    onClick={() => setDraft(item.prompt)}
                    className="workbench-card rounded-md p-3 text-left transition-colors hover:border-[var(--accent)]"
                  >
                    <span
                      className="font-telemetry block text-[10px] font-semibold uppercase"
                      style={{ color: "var(--accent)" }}
                    >
                      {item.modality}
                    </span>
                    <span className="mt-1 block text-xs leading-snug">{item.prompt}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {turns.map((turn) => (
          <article key={turn.id} className="mx-auto max-w-3xl space-y-3">
            <div className="flex items-start justify-between gap-3">
              <p className="text-base font-semibold leading-snug">{turn.question}</p>
              {sampleMode && (
                <span
                  className="font-telemetry shrink-0 rounded px-2 py-0.5 text-[10px] font-semibold uppercase"
                  style={{
                    color: "var(--status-warn)",
                    backgroundColor: "var(--status-warn-bg)",
                  }}
                >
                  Sample Preview
                </span>
              )}
            </div>

            <div className="workbench-card rounded-md p-4 sm:p-5 space-y-3.5">
              {turn.abstained && (
                <div
                  role="status"
                  className="rounded border px-3 py-2 text-xs"
                  style={{
                    borderColor: "var(--status-warn)",
                    backgroundColor: "var(--status-warn-bg)",
                    color: "var(--status-warn)",
                  }}
                >
                  <span className="font-semibold">Abstention Guard Activated: </span>
                  {turn.abstentionReason ?? "Retrieved relevance fell below grounding threshold."}
                </div>
              )}

              {turn.error && (
                <div
                  role="alert"
                  className="rounded border px-3 py-2 text-xs"
                  style={{
                    borderColor: "var(--status-err)",
                    backgroundColor: "var(--status-err-bg)",
                    color: "var(--status-err)",
                  }}
                >
                  {turn.error}
                </div>
              )}

              <div className="whitespace-pre-wrap text-sm leading-7">
                {turn.answer
                  ? renderAnswerWithCitations(turn, activeCitationKey, onSelectCitation)
                  : turn.streaming
                    ? "Retrieving candidate chunks..."
                    : ""}
                {turn.streaming && <span className="stream-caret" aria-hidden="true" />}
              </div>

              {turn.citations.length > 0 && (
                <div
                  className="flex flex-wrap items-center gap-1.5 border-t pt-3"
                  style={{ borderColor: "var(--border-hairline)" }}
                >
                  <span
                    className="text-[11px] font-semibold"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Verified Sources:
                  </span>
                  {turn.citations.map((cit) => {
                    const key = `${turn.id}:${cit.citation_index}`;
                    return (
                      <button
                        key={key}
                        type="button"
                        data-active={activeCitationKey === key ? "true" : "false"}
                        onClick={() => onSelectCitation(turn.id, cit)}
                        className="citation-seal min-h-[32px] rounded px-2 py-1 text-[11px] font-medium"
                      >
                        [{cit.citation_index}] {cit.filename} p.{cit.page_number ?? 1} (
                        {cit.modality})
                      </button>
                    );
                  })}
                </div>
              )}

              <div
                className="flex flex-wrap items-center justify-between gap-2 border-t pt-2.5 font-telemetry text-[11px]"
                style={{
                  borderColor: "var(--border-hairline)",
                  color: "var(--text-muted)",
                }}
              >
                <div className="flex flex-wrap items-center gap-3">
                  <span>{turn.retrievalMode}</span>
                  {turn.timings && <span>{turn.timings.total_ms.toFixed(0)} ms</span>}
                  {turn.timings && turn.timings.ttft_ms > 0 && (
                    <span>TTFT {turn.timings.ttft_ms.toFixed(0)} ms</span>
                  )}
                  {turn.usage && <span>${turn.usage.estimated_cost_usd.toFixed(5)}</span>}
                </div>

                <div className="flex items-center gap-2">
                  {turn.answer && (
                    <button
                      type="button"
                      onClick={() => void handleCopy(turn)}
                      className="btn-ghost inline-flex min-h-[32px] items-center gap-1 rounded px-2 font-sans text-xs font-medium"
                    >
                      <CopyIcon copied={copiedTurnId === turn.id} />
                      <span>{copiedTurnId === turn.id ? "Copied" : "Copy"}</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => onInspectTurnDebug(turn.id)}
                    className="font-sans text-xs font-semibold underline underline-offset-2"
                    style={{ color: "var(--accent)" }}
                  >
                    Audit Scores
                  </button>
                </div>
              </div>
            </div>
          </article>
        ))}
      </div>

      {/* Bottom Grounded Query Composer */}
      <form
        onSubmit={handleSubmit}
        className="border-t p-3 sm:px-7 sm:py-4"
        style={{
          borderColor: "var(--border-hairline)",
          backgroundColor: "var(--bg-surface)",
        }}
      >
        <div className="mx-auto max-w-3xl space-y-2">
          <div className="flex items-center justify-between gap-2">
            <label htmlFor="rag-query-input" className="text-xs font-semibold">
              Grounded Query
            </label>
            <span className="font-telemetry text-[11px]" style={{ color: "var(--text-muted)" }}>
              {scopedDocCount > 0
                ? `Scoped to ${scopedDocCount} document(s)`
                : sampleMode
                  ? "Local Sample Preview corpus"
                  : "All indexed tenant documents"}
            </span>
          </div>

          <div className="flex flex-col gap-2 sm:flex-row">
            <textarea
              id="rag-query-input"
              rows={2}
              value={draft}
              onChange={(e) => {
                setDraft(e.target.value);
                if (validationError) setValidationError(null);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleSubmit(e);
                }
              }}
              placeholder="Ask about exact SKU/SLA tables, policy clauses, or quarterly chart trends..."
              className="workbench-surface flex-1 resize-none rounded-md border px-3 py-2 text-sm"
            />
            {isStreaming ? (
              <button
                type="button"
                onClick={onCancelStream}
                className="btn-secondary min-h-[44px] shrink-0 rounded-md px-5 py-2 text-xs font-semibold"
              >
                Stop Stream
              </button>
            ) : (
              <button
                type="submit"
                className="btn-primary min-h-[44px] shrink-0 rounded-md px-5 py-2 text-xs font-semibold"
              >
                Run Grounded Query
              </button>
            )}
          </div>

          {validationError && (
            <p role="alert" className="text-xs font-medium" style={{ color: "var(--status-err)" }}>
              {validationError}
            </p>
          )}
        </div>
      </form>
    </section>
  );
}
