import type { ChatTurn, CitationItem, WorkspaceConfig } from "../types";
import { AuthenticatedImage } from "./AuthenticatedImage";
import { MarkdownTable } from "./MarkdownTable";

interface EvidenceDebuggerPanelProps {
  config: WorkspaceConfig;
  activeTab: "evidence" | "debugger";
  onTabChange: (tab: "evidence" | "debugger") => void;
  selectedCitation: CitationItem | null;
  activeTurn: ChatTurn | null;
  onExpandImage: (src: string, title: string) => void;
}

function fmtScore(value: number | null | undefined): string {
  if (value === null || value === undefined) return "-";
  return value.toFixed(3);
}

function ScoreCell({
  value,
  max = 1.0,
  color,
}: {
  value: number | null | undefined;
  max?: number;
  color: string;
}) {
  if (value === null || value === undefined) {
    return (
      <span className="font-telemetry text-[11px]" style={{ color: "var(--text-muted)" }}>
        -
      </span>
    );
  }
  const pct = Math.max(4, Math.min(100, (value / max) * 100));
  return (
    <div className="space-y-1">
      <span className="block text-right font-telemetry text-[11px]">{fmtScore(value)}</span>
      <div
        className="h-1 w-full overflow-hidden rounded-full"
        style={{ backgroundColor: "var(--bg-subtle)" }}
        aria-hidden="true"
      >
        <div className="h-full" style={{ width: `${pct}%`, backgroundColor: color }} />
      </div>
    </div>
  );
}

export function EvidenceDebuggerPanel({
  config,
  activeTab,
  onTabChange,
  selectedCitation,
  activeTurn,
  onExpandImage,
}: EvidenceDebuggerPanelProps) {
  const debug = activeTurn?.retrievalDebug ?? null;
  const timings = activeTurn?.timings ?? null;
  const usage = activeTurn?.usage ?? null;

  const latencyTotal = timings
    ? Math.max(
        1,
        timings.embed_ms + timings.retrieve_ms + timings.rerank_ms + timings.generate_ms
      )
    : 1;

  return (
    <section
      aria-label="Evidence Viewer and Retrieval Debugger"
      className="flex h-full flex-col overflow-hidden"
    >
      <div
        role="tablist"
        aria-label="Inspector mode"
        className="grid grid-cols-2 border-b"
        style={{ borderColor: "var(--border-hairline)" }}
      >
        <button
          role="tab"
          type="button"
          aria-selected={activeTab === "evidence"}
          onClick={() => onTabChange("evidence")}
          className="min-h-[44px] border-b-2 px-3 py-2 text-xs font-semibold"
          style={{
            borderColor: activeTab === "evidence" ? "var(--accent)" : "transparent",
            color: activeTab === "evidence" ? "var(--text-primary)" : "var(--text-muted)",
            backgroundColor: activeTab === "evidence" ? "var(--bg-surface)" : "transparent",
          }}
        >
          Visual Evidence
        </button>
        <button
          role="tab"
          type="button"
          aria-selected={activeTab === "debugger"}
          onClick={() => onTabChange("debugger")}
          className="min-h-[44px] border-b-2 px-3 py-2 text-xs font-semibold"
          style={{
            borderColor: activeTab === "debugger" ? "var(--accent)" : "transparent",
            color: activeTab === "debugger" ? "var(--text-primary)" : "var(--text-muted)",
            backgroundColor: activeTab === "debugger" ? "var(--bg-surface)" : "transparent",
          }}
        >
          Retrieval Debugger
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {activeTab === "evidence" ? (
          selectedCitation ? (
            <div className="space-y-3.5">
              <div className="flex items-center justify-between gap-2">
                <span className="citation-seal rounded px-2 py-0.5 text-xs font-semibold">
                  Source [{selectedCitation.citation_index}]
                </span>
                <span
                  className="font-telemetry rounded px-2 py-0.5 text-[10px] font-semibold uppercase"
                  style={{
                    color:
                      selectedCitation.modality === "chart"
                        ? "var(--mod-chart)"
                        : selectedCitation.modality === "table"
                          ? "var(--mod-table)"
                          : "var(--mod-text)",
                    backgroundColor:
                      selectedCitation.modality === "chart"
                        ? "var(--mod-chart-bg)"
                        : selectedCitation.modality === "table"
                          ? "var(--mod-table-bg)"
                          : "var(--mod-text-bg)",
                  }}
                >
                  {selectedCitation.modality} | Page {selectedCitation.page_number ?? 1}
                </span>
              </div>

              <div>
                <h3 className="text-base font-semibold break-words">{selectedCitation.filename}</h3>
                {selectedCitation.section_heading && (
                  <p className="mt-0.5 text-xs" style={{ color: "var(--text-muted)" }}>
                    {selectedCitation.section_heading}
                  </p>
                )}
              </div>

              {selectedCitation.modality === "chart" && selectedCitation.image_url && (
                <div className="workbench-card rounded-md p-2.5 space-y-2">
                  <p
                    className="font-telemetry text-[10px] font-semibold uppercase"
                    style={{ color: "var(--mod-chart)" }}
                  >
                    Original Cropped PDF Chart Asset
                  </p>
                  <AuthenticatedImage
                    imageUrl={selectedCitation.image_url}
                    alt={`Original chart crop for citation ${selectedCitation.citation_index} from ${selectedCitation.filename}`}
                    config={config}
                    onExpand={(src) =>
                      onExpandImage(
                        src,
                        `[${selectedCitation.citation_index}] ${selectedCitation.filename} (Page ${selectedCitation.page_number ?? 1})`
                      )
                    }
                  />
                </div>
              )}

              <div className="space-y-1.5">
                <p className="text-[11px] font-semibold" style={{ color: "var(--text-muted)" }}>
                  Grounded Source Excerpt
                </p>
                {selectedCitation.modality === "table" ? (
                  <MarkdownTable markdown={selectedCitation.excerpt} />
                ) : (
                  <blockquote
                    className="workbench-card rounded-md p-3 text-xs leading-relaxed whitespace-pre-wrap"
                    style={{ borderLeftWidth: "3px", borderLeftColor: "var(--accent)" }}
                  >
                    {selectedCitation.excerpt}
                  </blockquote>
                )}
              </div>

              <dl
                className="workbench-card grid grid-cols-2 gap-2 rounded-md p-2.5 font-telemetry text-[11px]"
                style={{ color: "var(--text-muted)" }}
              >
                <div>
                  <dt className="text-[10px] font-semibold uppercase">Document ID</dt>
                  <dd className="truncate">{selectedCitation.document_id}</dd>
                </div>
                <div>
                  <dt className="text-[10px] font-semibold uppercase">Chunk ID</dt>
                  <dd className="truncate">{selectedCitation.chunk_id}</dd>
                </div>
              </dl>
            </div>
          ) : (
            <div
              className="workbench-card rounded-md p-4 text-xs leading-relaxed space-y-2"
              style={{ color: "var(--text-muted)" }}
            >
              <p className="font-semibold" style={{ color: "var(--text-primary)" }}>
                Visual Citation Inspector
              </p>
              <p>
                Click any inline citation badge such as <span className="font-telemetry">[1]</span>{" "}
                inside a generated answer to verify the grounded excerpt and view the cropped PDF
                chart asset.
              </p>
            </div>
          )
        ) : !activeTurn || !debug ? (
          <div
            className="workbench-card rounded-md p-4 text-xs leading-relaxed space-y-2"
            style={{ color: "var(--text-muted)" }}
          >
            <p className="font-semibold" style={{ color: "var(--text-primary)" }}>
              Retrieval Telemetry & Ranking Audit
            </p>
            <p>
              Run a query (or open Local Sample Preview) to inspect Stage 1 Vector & FTS scores,
              Reciprocal Rank Fusion, Stage 2 Reranker weights, stacked latency breakdown, and USD
              cost accounting.
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            <div className="grid grid-cols-3 gap-2">
              <div className="workbench-card rounded-md p-2.5">
                <p className="text-[10px] font-semibold" style={{ color: "var(--text-muted)" }}>
                  Candidates
                </p>
                <p className="font-telemetry mt-0.5 text-lg font-semibold">
                  {debug.candidates_considered}
                </p>
              </div>
              <div className="workbench-card rounded-md p-2.5">
                <p className="text-[10px] font-semibold" style={{ color: "var(--text-muted)" }}>
                  Selected
                </p>
                <p className="font-telemetry mt-0.5 text-lg font-semibold">
                  {debug.chunks_selected}
                </p>
              </div>
              <div className="workbench-card rounded-md p-2.5">
                <p className="text-[10px] font-semibold" style={{ color: "var(--text-muted)" }}>
                  PNGs Sent
                </p>
                <p
                  className="font-telemetry mt-0.5 text-lg font-semibold"
                  style={{ color: "var(--mod-chart)" }}
                >
                  {debug.images_attached}
                </p>
              </div>
            </div>

            {timings && (
              <div className="workbench-card rounded-md p-3 space-y-2.5">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-semibold">Stage Latency Breakdown</h3>
                  <span className="font-telemetry text-xs font-semibold">
                    {timings.total_ms.toFixed(1)} ms
                  </span>
                </div>

                {/* Stacked Stage Latency Bar */}
                <div
                  className="flex h-2 w-full overflow-hidden rounded-full"
                  style={{ backgroundColor: "var(--bg-subtle)" }}
                  aria-hidden="true"
                >
                  <div
                    style={{
                      width: `${(timings.embed_ms / latencyTotal) * 100}%`,
                      backgroundColor: "var(--mod-text)",
                    }}
                  />
                  <div
                    style={{
                      width: `${(timings.retrieve_ms / latencyTotal) * 100}%`,
                      backgroundColor: "var(--mod-table)",
                    }}
                  />
                  <div
                    style={{
                      width: `${(timings.rerank_ms / latencyTotal) * 100}%`,
                      backgroundColor: "var(--mod-chart)",
                    }}
                  />
                  <div
                    style={{
                      width: `${(timings.generate_ms / latencyTotal) * 100}%`,
                      backgroundColor: "var(--accent)",
                    }}
                  />
                </div>

                <dl className="grid grid-cols-2 gap-y-1 font-telemetry text-[11px]">
                  <dt className="flex items-center gap-1.5" style={{ color: "var(--text-muted)" }}>
                    <span
                      className="inline-block h-2 w-2 rounded-sm"
                      style={{ backgroundColor: "var(--mod-text)" }}
                    />
                    Embed
                  </dt>
                  <dd className="text-right">{timings.embed_ms.toFixed(1)} ms</dd>
                  <dt className="flex items-center gap-1.5" style={{ color: "var(--text-muted)" }}>
                    <span
                      className="inline-block h-2 w-2 rounded-sm"
                      style={{ backgroundColor: "var(--mod-table)" }}
                    />
                    Hybrid RRF SQL
                  </dt>
                  <dd className="text-right">{timings.retrieve_ms.toFixed(1)} ms</dd>
                  <dt className="flex items-center gap-1.5" style={{ color: "var(--text-muted)" }}>
                    <span
                      className="inline-block h-2 w-2 rounded-sm"
                      style={{ backgroundColor: "var(--mod-chart)" }}
                    />
                    Rerank
                  </dt>
                  <dd className="text-right">{timings.rerank_ms.toFixed(1)} ms</dd>
                  <dt className="flex items-center gap-1.5" style={{ color: "var(--text-muted)" }}>
                    <span
                      className="inline-block h-2 w-2 rounded-sm"
                      style={{ backgroundColor: "var(--accent)" }}
                    />
                    Generate (TTFT {timings.ttft_ms.toFixed(0)}ms)
                  </dt>
                  <dd className="text-right">{timings.generate_ms.toFixed(1)} ms</dd>
                </dl>
              </div>
            )}

            {usage && (
              <div className="workbench-card rounded-md p-3 space-y-1.5">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-semibold">Token & USD Accounting</h3>
                  <span className="font-telemetry text-xs font-semibold">
                    ${usage.estimated_cost_usd.toFixed(6)}
                  </span>
                </div>
                <p className="font-telemetry text-[11px]" style={{ color: "var(--text-muted)" }}>
                  Embed {usage.embedding_tokens} | In {usage.input_tokens} | Out{" "}
                  {usage.output_tokens} | Total {usage.total_tokens}
                </p>
                {activeTurn.requestId && (
                  <p
                    className="truncate font-telemetry text-[10px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    X-Request-ID: {activeTurn.requestId}
                  </p>
                )}
              </div>
            )}

            <div className="space-y-1.5">
              <h3 className="text-xs font-semibold">Candidate Ranking Matrix</h3>
              <div className="workbench-card overflow-x-auto rounded-md">
                <table className="w-full border-collapse text-left text-[11px]">
                  <thead style={{ backgroundColor: "var(--bg-rail)" }}>
                    <tr>
                      <th
                        className="border-b px-2 py-2 font-semibold"
                        style={{ borderColor: "var(--border-hairline)" }}
                      >
                        Source
                      </th>
                      <th
                        className="border-b px-2 py-2 text-right font-telemetry"
                        style={{ borderColor: "var(--border-hairline)" }}
                      >
                        Vec
                      </th>
                      <th
                        className="border-b px-2 py-2 text-right font-telemetry"
                        style={{ borderColor: "var(--border-hairline)" }}
                      >
                        FTS
                      </th>
                      <th
                        className="border-b px-2 py-2 text-right font-telemetry"
                        style={{ borderColor: "var(--border-hairline)" }}
                      >
                        Rerank
                      </th>
                      <th
                        className="border-b px-2 py-2 font-semibold"
                        style={{ borderColor: "var(--border-hairline)" }}
                      >
                        State
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {debug.candidates.map((cand) => (
                      <tr
                        key={cand.chunk_id}
                        className="border-b last:border-b-0"
                        style={{ borderColor: "var(--border-hairline)" }}
                      >
                        <td className="px-2 py-2">
                          <span
                            className="block max-w-[110px] truncate font-medium"
                            title={cand.filename}
                          >
                            {cand.filename}
                          </span>
                          <span
                            className="font-telemetry text-[10px]"
                            style={{ color: "var(--text-muted)" }}
                          >
                            p.{cand.page_number ?? 1} | {cand.modality}
                          </span>
                        </td>
                        <td className="px-2 py-2 align-middle">
                          <ScoreCell value={cand.vector_score} color="var(--mod-text)" />
                        </td>
                        <td className="px-2 py-2 align-middle">
                          <ScoreCell value={cand.fts_score} color="var(--mod-table)" />
                        </td>
                        <td className="px-2 py-2 align-middle">
                          <ScoreCell value={cand.rerank_score} color="var(--accent)" />
                        </td>
                        <td className="px-2 py-2 align-middle text-[10px] font-semibold">
                          {cand.dropped_by_budget ? (
                            <span style={{ color: "var(--status-warn)" }}>Trimmed</span>
                          ) : cand.selected ? (
                            <span style={{ color: "var(--status-ok)" }}>
                              {cand.image_attached ? "Used + PNG" : "Used"}
                            </span>
                          ) : (
                            <span style={{ color: "var(--text-muted)" }}>Ranked</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
