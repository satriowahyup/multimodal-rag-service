import { useCallback, useEffect, useRef, useState } from "react";
import {
  deleteDocumentById,
  fetchDocuments,
  fetchHealth,
  streamRagQuery,
  uploadDocumentFile,
} from "./api";
import { ChatWorkbench } from "./components/ChatWorkbench";
import { DocumentLibraryPanel } from "./components/DocumentLibraryPanel";
import { EvidenceDebuggerPanel } from "./components/EvidenceDebuggerPanel";
import { CloseIcon, SlidersIcon, ThemeIcon } from "./components/Icons";
import { SettingsDrawer } from "./components/SettingsDrawer";
import { SAMPLE_DOCUMENTS, SAMPLE_INITIAL_TURN } from "./sampleData";
import type {
  ChatTurn,
  CitationItem,
  DocumentItem,
  HealthResponse,
  RetrievalMode,
  ThemeMode,
  WorkspaceConfig,
} from "./types";

const CONFIG_STORAGE_KEY = "multimodal_rag_workspace_v1";
const THEME_STORAGE_KEY = "multimodal_rag_theme_v1";

function loadInitialConfig(): WorkspaceConfig {
  try {
    const raw = localStorage.getItem(CONFIG_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<WorkspaceConfig>;
      return {
        tenantId: parsed.tenantId || "default",
        apiKey: parsed.apiKey || "",
        apiBaseUrl: parsed.apiBaseUrl || "",
      };
    }
  } catch {
    // Use defaults
  }
  return { tenantId: "default", apiKey: "", apiBaseUrl: "" };
}

function loadInitialTheme(): ThemeMode {
  try {
    const stored = localStorage.getItem(THEME_STORAGE_KEY);
    if (stored === "dark" || stored === "light") return stored;
  } catch {
    // Default to archival light mode
  }
  return "light";
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(loadInitialTheme);
  const [config, setConfig] = useState<WorkspaceConfig>(loadInitialConfig);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [sampleMode, setSampleMode] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthOffline, setHealthOffline] = useState(false);

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [docsLoading, setDocsLoading] = useState(true);
  const [docsError, setDocsError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);

  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid_rerank");
  const [provider, setProvider] = useState("gemini");
  const [model, setModel] = useState("gemini-4-hydrogen");
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const streamAbortRef = useRef<AbortController | null>(null);

  const [rightTab, setRightTab] = useState<"evidence" | "debugger">("evidence");
  const [selectedCitation, setSelectedCitation] = useState<CitationItem | null>(null);
  const [activeCitationKey, setActiveCitationKey] = useState<string | null>(null);
  const [activeDebugTurnId, setActiveDebugTurnId] = useState<string | null>(null);

  const [mobilePane, setMobilePane] = useState<"library" | "query" | "inspector">("query");
  const [lightbox, setLightbox] = useState<{ src: string; title: string } | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage quota errors
    }
  }, [theme]);

  useEffect(() => {
    if (!lightbox) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setLightbox(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightbox]);

  const refreshHealth = useCallback(async () => {
    try {
      const res = await fetchHealth(config);
      setHealth(res);
      setHealthOffline(false);
    } catch {
      setHealth(null);
      setHealthOffline(true);
    }
  }, [config]);

  const refreshDocuments = useCallback(async () => {
    setDocsLoading(true);
    setDocsError(null);
    try {
      const res = await fetchDocuments(config);
      setDocuments(res.items);
    } catch (err: unknown) {
      setDocsError(err instanceof Error ? err.message : "Failed to reach document API.");
    } finally {
      setDocsLoading(false);
    }
  }, [config]);

  useEffect(() => {
    if (sampleMode) return;
    void refreshHealth();
    void refreshDocuments();
  }, [sampleMode, refreshHealth, refreshDocuments]);

  useEffect(() => {
    if (sampleMode) return;
    const hasActiveJob = documents.some(
      (d) => d.status === "pending" || d.status === "processing"
    );
    if (!hasActiveJob) return;
    const timer = window.setInterval(() => {
      void refreshDocuments();
    }, 2000);
    return () => window.clearInterval(timer);
  }, [sampleMode, documents, refreshDocuments]);

  const handleEnterSampleMode = () => {
    setSampleMode(true);
    setTurns([SAMPLE_INITIAL_TURN]);
    setSelectedCitation(SAMPLE_INITIAL_TURN.citations[0]);
    setActiveCitationKey(
      `${SAMPLE_INITIAL_TURN.id}:${SAMPLE_INITIAL_TURN.citations[0].citation_index}`
    );
    setActiveDebugTurnId(SAMPLE_INITIAL_TURN.id);
    setRightTab("evidence");
    setSelectedDocIds([]);
  };

  const handleExitSampleMode = () => {
    setSampleMode(false);
    setTurns([]);
    setSelectedCitation(null);
    setActiveCitationKey(null);
    setActiveDebugTurnId(null);
    setSelectedDocIds([]);
  };

  const handleSaveConfig = (next: WorkspaceConfig) => {
    setConfig(next);
    setSelectedDocIds([]);
    try {
      localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore persistence failures
    }
  };

  const handleUploadFiles = async (files: FileList | File[]) => {
    setUploading(true);
    setUploadNotice(null);
    setDocsError(null);
    const list = Array.from(files);
    try {
      let dedupCount = 0;
      for (const file of list) {
        const res = await uploadDocumentFile(config, file);
        if (res.deduplicated) dedupCount += 1;
      }
      setUploadNotice(
        dedupCount > 0
          ? `Processed ${list.length} file(s) (${dedupCount} deduplicated via SHA-256).`
          : `Queued ${list.length} file(s) for multimodal indexing.`
      );
      await refreshDocuments();
    } catch (err: unknown) {
      setDocsError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDocument = async (docId: string) => {
    try {
      await deleteDocumentById(config, docId);
      setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
      await refreshDocuments();
    } catch (err: unknown) {
      setDocsError(err instanceof Error ? err.message : "Failed to delete document.");
    }
  };

  const handleToggleScopeDoc = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const handleSubmitQuery = async (question: string) => {
    if (sampleMode) {
      const turnId = `sample-turn-${Date.now()}`;
      const lower = question.toLowerCase();
      const isOutOfScope = !/(apac|margin|sku|revenue|rpo|rto|sla|postgres|q3|q4|chart)/.test(
        lower
      );
      const simulatedTurn: ChatTurn = isOutOfScope
        ? {
            ...SAMPLE_INITIAL_TURN,
            id: turnId,
            question,
            answer:
              "I cannot answer this question based on the Local Sample Preview corpus. No sufficiently relevant supporting evidence was found.",
            abstained: true,
            abstentionReason:
              "Maximum rerank relevance (0.120) is below threshold (0.35) [Local Sample Preview].",
            citations: [],
            sources: [],
            retrievalMode,
            provider,
            model,
            timings: {
              embed_ms: 42.0,
              retrieve_ms: 11.4,
              rerank_ms: 98.2,
              ttft_ms: 0,
              generate_ms: 0,
              total_ms: 151.6,
            },
          }
        : {
            ...SAMPLE_INITIAL_TURN,
            id: turnId,
            question,
            retrievalMode,
            provider,
            model,
          };
      setTurns((prev) => [...prev, simulatedTurn]);
      setActiveDebugTurnId(turnId);
      if (simulatedTurn.citations.length > 0) {
        setSelectedCitation(simulatedTurn.citations[0]);
        setActiveCitationKey(`${turnId}:${simulatedTurn.citations[0].citation_index}`);
      }
      return;
    }

    const turnId = `turn-${Date.now()}`;
    const initialTurn: ChatTurn = {
      id: turnId,
      question,
      answer: "",
      streaming: true,
      abstained: false,
      abstentionReason: null,
      error: null,
      requestId: null,
      retrievalMode,
      provider,
      model,
      sources: [],
      citations: [],
      retrievalDebug: null,
      timings: null,
      usage: null,
    };

    setTurns((prev) => [...prev, initialTurn]);
    setActiveDebugTurnId(turnId);
    setIsStreaming(true);

    const controller = new AbortController();
    streamAbortRef.current = controller;

    const patchTurn = (updater: (current: ChatTurn) => ChatTurn) => {
      setTurns((prev) => prev.map((t) => (t.id === turnId ? updater(t) : t)));
    };

    try {
      await streamRagQuery(
        config,
        {
          query: question,
          retrieval_mode: retrievalMode,
          provider: provider || null,
          model: model.trim() || null,
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
          include_debug: true,
        },
        {
          onRetrieval: (payload) => {
            patchTurn((t) => ({
              ...t,
              retrievalDebug: payload.retrieval_debug,
              sources: payload.sources,
            }));
          },
          onToken: (delta) => {
            patchTurn((t) => ({ ...t, answer: t.answer + delta }));
          },
          onCitations: (citations) => {
            patchTurn((t) => ({ ...t, citations }));
            if (citations.length > 0) {
              setSelectedCitation(citations[0]);
              setActiveCitationKey(`${turnId}:${citations[0].citation_index}`);
            }
          },
          onDone: (payload) => {
            patchTurn((t) => ({
              ...t,
              streaming: false,
              requestId: payload.request_id,
              abstained: payload.abstained,
              abstentionReason: payload.abstention_reason,
              usage: payload.usage,
              timings: payload.timings_ms,
            }));
          },
          onError: (message) => {
            patchTurn((t) => ({ ...t, streaming: false, error: message }));
          },
        },
        controller.signal
      );
    } catch (err: unknown) {
      if (!controller.signal.aborted) {
        patchTurn((t) => ({
          ...t,
          streaming: false,
          error: err instanceof Error ? err.message : "Streaming request failed.",
        }));
      } else {
        patchTurn((t) => ({ ...t, streaming: false }));
      }
    } finally {
      setIsStreaming(false);
      streamAbortRef.current = null;
    }
  };

  const visibleDocuments = sampleMode ? SAMPLE_DOCUMENTS : documents;
  const activeTurn =
    turns.find((t) => t.id === activeDebugTurnId) ?? turns[turns.length - 1] ?? null;

  return (
    <div className="flex h-screen flex-col overflow-hidden">
      <header
        className="workbench-surface flex shrink-0 items-center justify-between gap-2 border-b px-3 py-2 sm:px-4"
        style={{ borderColor: "var(--border-hairline)" }}
      >
        <div className="flex min-w-0 items-center gap-3">
          <span className="font-editorial truncate text-lg font-semibold tracking-tight">
            <span className="sm:hidden">Multimodal RAG</span>
            <span className="hidden sm:inline">Multimodal RAG Workbench</span>
          </span>

          {sampleMode ? (
            <button
              type="button"
              onClick={handleExitSampleMode}
              className="hidden sm:inline-flex items-center gap-1.5 rounded px-2 py-1 font-telemetry text-[11px] font-semibold"
              style={{
                backgroundColor: "var(--status-warn-bg)",
                color: "var(--status-warn)",
              }}
              title="Exit Local Sample Preview and reconnect to live backend"
            >
              Local Sample Preview (Exit)
            </button>
          ) : (
            <span
              className="hidden md:inline-flex items-center gap-1.5 rounded px-2 py-0.5 font-telemetry text-[11px] font-medium"
              style={{
                backgroundColor: healthOffline
                  ? "var(--status-err-bg)"
                  : health?.status === "ok"
                    ? "var(--status-ok-bg)"
                    : "var(--status-warn-bg)",
                color: healthOffline
                  ? "var(--status-err)"
                  : health?.status === "ok"
                    ? "var(--status-ok)"
                    : "var(--status-warn)",
              }}
            >
              <span
                aria-hidden="true"
                className="inline-block h-1.5 w-1.5 rounded-full"
                style={{ backgroundColor: "currentColor" }}
              />
              {healthOffline
                ? "API Offline"
                : health?.status === "ok"
                  ? `API Ready v${health.version}`
                  : health
                    ? `Degraded (${health.status})`
                    : "Connecting..."}
            </span>
          )}
        </div>

        <nav aria-label="Workspace controls" className="flex shrink-0 items-center gap-1.5 sm:gap-2">
          {sampleMode && (
            <button
              type="button"
              onClick={handleExitSampleMode}
              className="btn-secondary inline-flex min-h-[40px] items-center rounded px-2.5 text-xs font-semibold sm:hidden"
            >
              Exit Sample
            </button>
          )}
          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            className="btn-secondary inline-flex min-h-[40px] items-center gap-1.5 rounded px-2.5 text-xs font-semibold whitespace-nowrap sm:px-3"
            aria-label={`Workspace settings for tenant ${config.tenantId || "default"}`}
          >
            <SlidersIcon />
            <span className="max-w-[90px] truncate font-telemetry sm:max-w-[140px]">
              {config.tenantId || "default"}
            </span>
          </button>
          <button
            type="button"
            onClick={() => setTheme((prev) => (prev === "light" ? "dark" : "light"))}
            className="btn-secondary inline-flex min-h-[40px] items-center gap-1.5 rounded px-2.5 text-xs font-semibold whitespace-nowrap sm:px-3"
            aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
          >
            <ThemeIcon dark={theme === "dark"} />
            <span className="hidden sm:inline">
              {theme === "light" ? "Dark" : "Light"}
            </span>
          </button>
        </nav>
      </header>

      {/* Mobile breakpoint switcher (< 1024px) */}
      <div
        role="tablist"
        aria-label="Mobile workspace view"
        className="grid grid-cols-3 border-b lg:hidden"
        style={{
          borderColor: "var(--border-hairline)",
          backgroundColor: "var(--bg-rail)",
        }}
      >
        {(
          [
            { id: "library", label: `Library (${visibleDocuments.length})` },
            { id: "query", label: "Query" },
            { id: "inspector", label: "Evidence" },
          ] as const
        ).map((tab) => (
          <button
            key={tab.id}
            role="tab"
            type="button"
            aria-selected={mobilePane === tab.id}
            onClick={() => setMobilePane(tab.id)}
            className="min-h-[44px] border-b-2 text-xs font-semibold"
            style={{
              borderColor: mobilePane === tab.id ? "var(--accent)" : "transparent",
              color: mobilePane === tab.id ? "var(--text-primary)" : "var(--text-muted)",
            }}
          >
            {tab.label}
          </button>
        ))}
      </div>

      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[316px_minmax(0,1fr)_400px]">
        <aside
          className={`workbench-rail min-h-0 border-r ${
            mobilePane === "library" ? "block" : "hidden lg:block"
          }`}
        >
          <DocumentLibraryPanel
            config={config}
            sampleMode={sampleMode}
            documents={visibleDocuments}
            loading={!sampleMode && docsLoading}
            error={docsError}
            uploading={uploading}
            uploadNotice={uploadNotice}
            selectedDocIds={selectedDocIds}
            onToggleScopeDoc={handleToggleScopeDoc}
            onUploadFiles={handleUploadFiles}
            onDeleteDocument={handleDeleteDocument}
            onRefresh={() => {
              void refreshHealth();
              void refreshDocuments();
            }}
            onEnterSampleMode={handleEnterSampleMode}
            onExpandImage={(src, title) => setLightbox({ src, title })}
          />
        </aside>

        <div
          className={`min-h-0 min-w-0 ${mobilePane === "query" ? "block" : "hidden lg:block"}`}
        >
          <ChatWorkbench
            turns={turns}
            sampleMode={sampleMode}
            isStreaming={isStreaming}
            retrievalMode={retrievalMode}
            provider={provider}
            model={model}
            scopedDocCount={selectedDocIds.length}
            activeCitationKey={activeCitationKey}
            onRetrievalModeChange={setRetrievalMode}
            onProviderChange={setProvider}
            onModelChange={setModel}
            onSubmitQuery={handleSubmitQuery}
            onCancelStream={() => streamAbortRef.current?.abort()}
            onClearTurns={() => {
              setTurns([]);
              setSelectedCitation(null);
              setActiveCitationKey(null);
              setActiveDebugTurnId(null);
            }}
            onEnterSampleMode={handleEnterSampleMode}
            onSelectCitation={(turnId, citation) => {
              setSelectedCitation(citation);
              setActiveCitationKey(`${turnId}:${citation.citation_index}`);
              setActiveDebugTurnId(turnId);
              setRightTab("evidence");
              setMobilePane("inspector");
            }}
            onInspectTurnDebug={(turnId) => {
              setActiveDebugTurnId(turnId);
              setRightTab("debugger");
              setMobilePane("inspector");
            }}
          />
        </div>

        <aside
          className={`workbench-rail min-h-0 border-l ${
            mobilePane === "inspector" ? "block" : "hidden lg:block"
          }`}
        >
          <EvidenceDebuggerPanel
            config={config}
            activeTab={rightTab}
            onTabChange={setRightTab}
            selectedCitation={selectedCitation}
            activeTurn={activeTurn}
            onExpandImage={(src, title) => setLightbox({ src, title })}
          />
        </aside>
      </main>

      <SettingsDrawer
        open={settingsOpen}
        config={config}
        onClose={() => setSettingsOpen(false)}
        onSave={handleSaveConfig}
      />

      {lightbox && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={lightbox.title}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) setLightbox(null);
          }}
        >
          <div
            className="workbench-surface flex max-h-[90vh] w-full max-w-4xl flex-col rounded-md border p-4"
            style={{ boxShadow: "var(--shadow-modal)" }}
          >
            <div className="mb-3 flex items-center justify-between gap-4">
              <h3 className="truncate text-sm font-semibold">{lightbox.title}</h3>
              <button
                type="button"
                onClick={() => setLightbox(null)}
                className="btn-secondary inline-flex min-h-[44px] items-center gap-1.5 rounded px-3.5 text-xs font-semibold"
              >
                <CloseIcon />
                <span>Close (Esc)</span>
              </button>
            </div>
            <div className="flex-1 overflow-auto rounded bg-white p-3">
              <img
                src={lightbox.src}
                alt={lightbox.title}
                width={1200}
                height={750}
                className="mx-auto max-h-[72vh] w-auto object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
