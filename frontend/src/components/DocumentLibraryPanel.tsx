import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchDocumentChunks } from "../api";
import { SAMPLE_CHUNKS_BY_DOC } from "../sampleData";
import type {
  ChunkModality,
  DocumentChunkItem,
  DocumentItem,
  WorkspaceConfig,
} from "../types";
import { AuthenticatedImage } from "./AuthenticatedImage";
import {
  ChevronLeftIcon,
  RefreshIcon,
  SearchIcon,
  TrashIcon,
  UploadIcon,
} from "./Icons";
import { MarkdownTable } from "./MarkdownTable";

interface DocumentLibraryPanelProps {
  config: WorkspaceConfig;
  sampleMode: boolean;
  documents: DocumentItem[];
  loading: boolean;
  error: string | null;
  uploading: boolean;
  uploadNotice: string | null;
  selectedDocIds: string[];
  onToggleScopeDoc: (docId: string) => void;
  onUploadFiles: (files: FileList | File[]) => void;
  onDeleteDocument: (docId: string) => void;
  onRefresh: () => void;
  onEnterSampleMode: () => void;
  onExpandImage: (src: string, title: string) => void;
}

const MODALITY_STYLES: Record<ChunkModality, { color: string; bg: string }> = {
  text: { color: "var(--mod-text)", bg: "var(--mod-text-bg)" },
  table: { color: "var(--mod-table)", bg: "var(--mod-table-bg)" },
  chart: { color: "var(--mod-chart)", bg: "var(--mod-chart-bg)" },
};

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function DocumentLibraryPanel({
  config,
  sampleMode,
  documents,
  loading,
  error,
  uploading,
  uploadNotice,
  selectedDocIds,
  onToggleScopeDoc,
  onUploadFiles,
  onDeleteDocument,
  onRefresh,
  onEnterSampleMode,
  onExpandImage,
}: DocumentLibraryPanelProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [inspectedDoc, setInspectedDoc] = useState<DocumentItem | null>(null);
  const [modalityFilter, setModalityFilter] = useState<"all" | ChunkModality>("all");
  const [chunks, setChunks] = useState<DocumentChunkItem[]>([]);
  const [chunksLoading, setChunksLoading] = useState(false);
  const [chunksError, setChunksError] = useState<string | null>(null);

  const filteredDocuments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return documents;
    return documents.filter(
      (doc) =>
        doc.filename.toLowerCase().includes(q) ||
        doc.sha256_hash.toLowerCase().includes(q)
    );
  }, [documents, searchQuery]);

  const loadChunks = useCallback(
    async (docId: string, modality: "all" | ChunkModality) => {
      if (sampleMode) {
        const all = SAMPLE_CHUNKS_BY_DOC[docId] ?? [];
        setChunks(modality === "all" ? all : all.filter((c) => c.modality === modality));
        setChunksLoading(false);
        setChunksError(null);
        return;
      }
      setChunksLoading(true);
      setChunksError(null);
      try {
        const res = await fetchDocumentChunks(
          config,
          docId,
          modality === "all" ? undefined : modality
        );
        setChunks(res.items);
      } catch (err: unknown) {
        setChunksError(err instanceof Error ? err.message : "Unable to load document chunks.");
      } finally {
        setChunksLoading(false);
      }
    },
    [config, sampleMode]
  );

  useEffect(() => {
    if (!inspectedDoc) return;
    const latest = documents.find((d) => d.id === inspectedDoc.id);
    if (!latest) {
      setInspectedDoc(null);
      return;
    }
    if (latest.status === "indexed") {
      void loadChunks(latest.id, modalityFilter);
    }
  }, [inspectedDoc?.id, modalityFilter, documents, loadChunks]);

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    if (!sampleMode && event.dataTransfer.files?.length) {
      onUploadFiles(event.dataTransfer.files);
    }
  };

  if (inspectedDoc) {
    const liveDoc = documents.find((d) => d.id === inspectedDoc.id) ?? inspectedDoc;
    return (
      <section
        aria-label="Document Modality Inspector"
        className="flex h-full flex-col overflow-hidden"
      >
        <div
          className="border-b px-4 py-3"
          style={{ borderColor: "var(--border-hairline)" }}
        >
          <button
            type="button"
            onClick={() => setInspectedDoc(null)}
            className="mb-1.5 inline-flex items-center gap-1 text-xs font-semibold"
            style={{ color: "var(--accent)" }}
          >
            <ChevronLeftIcon />
            Back to Document Library
          </button>
          <h2 className="truncate text-base font-semibold" title={liveDoc.filename}>
            {liveDoc.filename}
          </h2>
          <p className="mt-0.5 font-telemetry text-[11px]" style={{ color: "var(--text-muted)" }}>
            {liveDoc.page_count ?? 1} pages | {liveDoc.chunk_count} indexed chunks
          </p>
        </div>

        <div
          role="tablist"
          aria-label="Filter chunks by modality"
          className="grid grid-cols-4 gap-1 border-b p-2.5"
          style={{ borderColor: "var(--border-hairline)" }}
        >
          {(["all", "text", "table", "chart"] as const).map((tab) => {
            const active = modalityFilter === tab;
            const count =
              tab === "all" ? liveDoc.chunk_count : (liveDoc.modality_counts?.[tab] ?? 0);
            return (
              <button
                key={tab}
                role="tab"
                type="button"
                aria-selected={active}
                onClick={() => setModalityFilter(tab)}
                className="min-h-[36px] rounded px-1.5 py-1 text-[11px] font-semibold capitalize"
                style={{
                  backgroundColor: active ? "var(--accent)" : "var(--bg-surface)",
                  color: active ? "var(--accent-ink)" : "var(--text-primary)",
                  border: `1px solid ${active ? "var(--accent)" : "var(--border-hairline)"}`,
                }}
              >
                {tab} ({count})
              </button>
            );
          })}
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto p-3">
          {chunksLoading && (
            <p className="py-8 text-center text-xs" style={{ color: "var(--text-muted)" }}>
              Loading indexed chunks...
            </p>
          )}
          {chunksError && (
            <div
              role="alert"
              className="rounded border p-3 text-xs"
              style={{
                borderColor: "var(--status-err)",
                backgroundColor: "var(--status-err-bg)",
                color: "var(--status-err)",
              }}
            >
              {chunksError}
            </div>
          )}
          {!chunksLoading && !chunksError && chunks.length === 0 && (
            <p className="py-8 text-center text-xs" style={{ color: "var(--text-muted)" }}>
              No chunks indexed for this modality filter.
            </p>
          )}
          {!chunksLoading &&
            !chunksError &&
            chunks.map((chunk) => {
              const badge = MODALITY_STYLES[chunk.modality];
              return (
                <article
                  key={chunk.id}
                  className="workbench-card rounded-md p-3 text-xs space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className="font-telemetry rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase"
                      style={{ color: badge.color, backgroundColor: badge.bg }}
                    >
                      {chunk.modality} | p.{chunk.page_number ?? 1}
                    </span>
                    <span
                      className="font-telemetry text-[11px]"
                      style={{ color: "var(--text-muted)" }}
                    >
                      #{chunk.chunk_index} | {chunk.token_count} tok
                    </span>
                  </div>
                  {chunk.section_heading && (
                    <p
                      className="text-[11px] font-semibold"
                      style={{ color: "var(--text-muted)" }}
                    >
                      {chunk.section_heading}
                    </p>
                  )}
                  {chunk.modality === "chart" && chunk.image_url && (
                    <AuthenticatedImage
                      imageUrl={chunk.image_url}
                      alt={`Chart on page ${chunk.page_number ?? 1} of ${liveDoc.filename}`}
                      config={config}
                      onExpand={(src) =>
                        onExpandImage(
                          src,
                          `${liveDoc.filename} (Page ${chunk.page_number ?? 1} Chart)`
                        )
                      }
                    />
                  )}
                  {chunk.modality === "table" ? (
                    <MarkdownTable markdown={chunk.content} />
                  ) : (
                    <p className="whitespace-pre-wrap leading-relaxed">{chunk.content}</p>
                  )}
                </article>
              );
            })}
        </div>
      </section>
    );
  }

  return (
    <section aria-label="Document Library" className="flex h-full flex-col overflow-hidden">
      <div
        className="flex items-center justify-between gap-2 border-b px-4 py-3"
        style={{ borderColor: "var(--border-hairline)" }}
      >
        <div className="min-w-0">
          <h2 className="text-base font-semibold leading-tight">Document Library</h2>
          <p className="mt-0.5 font-telemetry text-[11px]" style={{ color: "var(--text-muted)" }}>
            {sampleMode
              ? "Local Sample Preview (2 docs)"
              : `Workspace: ${config.tenantId || "default"} (${documents.length})`}
          </p>
        </div>
        {!sampleMode && (
          <button
            type="button"
            onClick={onRefresh}
            className="btn-secondary inline-flex min-h-[36px] items-center gap-1.5 rounded px-2.5 text-xs font-medium"
            aria-label="Refresh document library"
          >
            <RefreshIcon />
            <span>Sync</span>
          </button>
        )}
      </div>

      <div className="space-y-2.5 border-b p-3" style={{ borderColor: "var(--border-hairline)" }}>
        {sampleMode ? (
          <div
            className="rounded-md border p-3 text-xs space-y-1"
            style={{
              borderColor: "var(--status-warn)",
              backgroundColor: "var(--status-warn-bg)",
              color: "var(--status-warn)",
            }}
          >
            <p className="font-semibold">Local Sample Preview Active</p>
            <p style={{ color: "var(--text-primary)" }}>
              Click Inspect Chunks on any sample PDF below to audit text, Markdown tables, and
              cropped chart visuals.
            </p>
          </div>
        ) : (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            className="rounded-md border border-dashed p-3 text-center transition-colors"
            style={{
              borderColor: dragging ? "var(--accent)" : "var(--border-strong)",
              backgroundColor: dragging ? "var(--accent-soft)" : "var(--bg-surface)",
            }}
          >
            <input
              ref={fileInputRef}
              id="doc-upload-input"
              type="file"
              multiple
              accept=".pdf,.docx,.md,.markdown,.txt"
              className="sr-only"
              onChange={(e) => {
                if (e.target.files?.length) {
                  onUploadFiles(e.target.files);
                  e.target.value = "";
                }
              }}
            />
            <button
              type="button"
              disabled={uploading}
              onClick={() => fileInputRef.current?.click()}
              className="btn-primary inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded px-3 py-2 text-xs font-semibold"
            >
              <UploadIcon />
              <span>{uploading ? "Uploading & Queuing..." : "Upload Documents"}</span>
            </button>
            <p className="mt-2 text-[11px]" style={{ color: "var(--text-muted)" }}>
              Drop PDF, DOCX, MD, or TXT (SHA-256 deduplicated, max 50 MB)
            </p>
          </div>
        )}

        {uploadNotice && (
          <p
            role="status"
            className="rounded border px-2.5 py-1.5 text-xs font-medium"
            style={{
              borderColor: "var(--status-ok)",
              backgroundColor: "var(--status-ok-bg)",
              color: "var(--status-ok)",
            }}
          >
            {uploadNotice}
          </p>
        )}

        <div className="relative">
          <label htmlFor="doc-search-input" className="sr-only">
            Filter documents by filename or SHA-256 hash
          </label>
          <span
            className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2"
            style={{ color: "var(--text-muted)" }}
          >
            <SearchIcon />
          </span>
          <input
            id="doc-search-input"
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Filter by filename or hash..."
            className="workbench-surface min-h-[38px] w-full rounded border pl-8 pr-2.5 text-xs"
          />
        </div>
      </div>

      <div className="flex-1 space-y-2.5 overflow-y-auto p-3">
        {loading && documents.length === 0 && (
          <p className="py-8 text-center text-xs" style={{ color: "var(--text-muted)" }}>
            Loading workspace documents...
          </p>
        )}

        {error && !sampleMode && (
          <div
            role="alert"
            className="workbench-card rounded-md p-3.5 text-xs space-y-2.5"
            style={{ borderColor: "var(--border-strong)" }}
          >
            <div>
              <p className="font-semibold" style={{ color: "var(--status-err)" }}>
                Backend API Offline
              </p>
              <p className="mt-1 leading-relaxed" style={{ color: "var(--text-muted)" }}>
                {error}. Start FastAPI on port 8000, or load the offline sample corpus to test
                modality inspection, visual citations, and retrieval diagnostics.
              </p>
            </div>
            <div className="flex flex-col gap-2">
              <button
                type="button"
                onClick={onEnterSampleMode}
                className="btn-primary min-h-[40px] w-full rounded px-3 text-xs font-semibold"
              >
                Load Local Sample Preview
              </button>
              <button
                type="button"
                onClick={onRefresh}
                className="btn-secondary min-h-[36px] w-full rounded px-3 text-xs font-medium"
              >
                Retry Live Connection
              </button>
            </div>
          </div>
        )}

        {!loading && !error && filteredDocuments.length === 0 && (
          <div
            className="workbench-card rounded-md p-4 text-center text-xs space-y-2.5"
            style={{ color: "var(--text-muted)" }}
          >
            <p>
              {documents.length === 0
                ? `No documents indexed yet in tenant "${config.tenantId || "default"}".`
                : "No documents match your filter."}
            </p>
            {documents.length === 0 && !sampleMode && (
              <button
                type="button"
                onClick={onEnterSampleMode}
                className="btn-secondary min-h-[38px] w-full rounded px-3 text-xs font-semibold"
              >
                Explore Local Sample Preview
              </button>
            )}
          </div>
        )}

        {filteredDocuments.map((doc) => {
          const scoped = selectedDocIds.includes(doc.id);
          const textCnt = doc.modality_counts?.text ?? 0;
          const tableCnt = doc.modality_counts?.table ?? 0;
          const chartCnt = doc.modality_counts?.chart ?? 0;
          const totalMod = Math.max(1, textCnt + tableCnt + chartCnt);

          const statusStyle =
            doc.status === "indexed"
              ? { color: "var(--status-ok)", bg: "var(--status-ok-bg)" }
              : doc.status === "failed"
                ? { color: "var(--status-err)", bg: "var(--status-err-bg)" }
                : { color: "var(--status-warn)", bg: "var(--status-warn-bg)" };

          return (
            <article key={doc.id} className="workbench-card rounded-md p-3 text-xs space-y-2.5">
              <div className="flex items-start justify-between gap-2">
                <label className="flex min-w-0 items-start gap-2">
                  <input
                    type="checkbox"
                    checked={scoped}
                    disabled={doc.status !== "indexed"}
                    onChange={() => onToggleScopeDoc(doc.id)}
                    className="mt-0.5 h-4 w-4 shrink-0 accent-[var(--accent)]"
                    aria-label={`Scope query to ${doc.filename}`}
                  />
                  <span className="min-w-0">
                    <span className="block truncate font-semibold" title={doc.filename}>
                      {doc.filename}
                    </span>
                    <span
                      className="font-telemetry text-[11px]"
                      style={{ color: "var(--text-muted)" }}
                    >
                      {formatBytes(doc.file_size_bytes)} | {doc.sha256_hash.slice(0, 8)}
                    </span>
                  </span>
                </label>

                <span
                  className="font-telemetry shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase"
                  style={{ color: statusStyle.color, backgroundColor: statusStyle.bg }}
                >
                  {doc.status}
                </span>
              </div>

              {doc.deduplicated && (
                <p
                  className="font-telemetry rounded px-2 py-1 text-[10px] font-medium"
                  style={{
                    color: "var(--mod-table)",
                    backgroundColor: "var(--mod-table-bg)",
                  }}
                >
                  SHA-256 deduplicated (reused existing vectors)
                </p>
              )}

              {doc.status === "failed" && doc.error_message && (
                <p className="text-[11px]" style={{ color: "var(--status-err)" }}>
                  {doc.error_message}
                </p>
              )}

              {doc.status === "indexed" && (
                <div className="space-y-1.5">
                  <div
                    className="flex h-1.5 w-full overflow-hidden rounded-full"
                    style={{ backgroundColor: "var(--bg-subtle)" }}
                    aria-hidden="true"
                  >
                    {textCnt > 0 && (
                      <div
                        style={{
                          width: `${(textCnt / totalMod) * 100}%`,
                          backgroundColor: "var(--mod-text)",
                        }}
                      />
                    )}
                    {tableCnt > 0 && (
                      <div
                        style={{
                          width: `${(tableCnt / totalMod) * 100}%`,
                          backgroundColor: "var(--mod-table)",
                        }}
                      />
                    )}
                    {chartCnt > 0 && (
                      <div
                        style={{
                          width: `${(chartCnt / totalMod) * 100}%`,
                          backgroundColor: "var(--mod-chart)",
                        }}
                      />
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-2 font-telemetry text-[10px]">
                    <span style={{ color: "var(--mod-text)" }}>Text {textCnt}</span>
                    <span style={{ color: "var(--mod-table)" }}>Table {tableCnt}</span>
                    <span style={{ color: "var(--mod-chart)" }}>Chart {chartCnt}</span>
                  </div>
                </div>
              )}

              <div className="flex items-center gap-1.5 pt-0.5">
                <button
                  type="button"
                  disabled={doc.status !== "indexed"}
                  onClick={() => {
                    setModalityFilter("all");
                    setInspectedDoc(doc);
                  }}
                  className="btn-secondary min-h-[36px] flex-1 rounded px-2.5 py-1 text-xs font-semibold"
                >
                  Inspect Chunks
                </button>
                {!sampleMode && (
                  <button
                    type="button"
                    onClick={() => onDeleteDocument(doc.id)}
                    className="btn-secondary inline-flex min-h-[36px] min-w-[36px] items-center justify-center rounded px-2"
                    style={{ color: "var(--status-err)" }}
                    aria-label={`Delete ${doc.filename}`}
                    title={`Delete ${doc.filename}`}
                  >
                    <TrashIcon />
                  </button>
                )}
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
