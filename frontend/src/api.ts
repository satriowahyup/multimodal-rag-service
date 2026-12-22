import type {
  ChunkModality,
  CitationItem,
  DocumentChunkListResponse,
  DocumentItem,
  DocumentListResponse,
  HealthResponse,
  RetrievalDebug,
  RetrievalMode,
  TimingsMs,
  UsageMetrics,
  WorkspaceConfig,
} from "./types";

function buildBaseUrl(cfg: WorkspaceConfig): string {
  return cfg.apiBaseUrl.trim().replace(/\/+$/, "");
}

export function buildAuthHeaders(cfg: WorkspaceConfig): Record<string, string> {
  const headers: Record<string, string> = {};
  const tenant = cfg.tenantId.trim();
  if (tenant) {
    headers["X-Tenant-ID"] = tenant;
  }
  const key = cfg.apiKey.trim();
  if (key) {
    headers["X-API-Key"] = key;
  }
  return headers;
}

async function extractErrorMessage(resp: Response): Promise<string> {
  try {
    const body = (await resp.json()) as { error?: { message?: string }; detail?: string };
    if (body?.error?.message) return body.error.message;
    if (typeof body?.detail === "string") return body.detail;
  } catch {
    // Fallback to status text below
  }
  return `Request failed with HTTP ${resp.status}`;
}

export async function fetchHealth(cfg: WorkspaceConfig): Promise<HealthResponse> {
  const resp = await fetch(`${buildBaseUrl(cfg)}/health`);
  const data = (await resp.json()) as HealthResponse;
  if (!resp.ok && !data?.status) {
    throw new Error(`Health check failed (HTTP ${resp.status})`);
  }
  return data;
}

export async function fetchDocuments(cfg: WorkspaceConfig): Promise<DocumentListResponse> {
  const resp = await fetch(`${buildBaseUrl(cfg)}/v1/documents?limit=100`, {
    headers: buildAuthHeaders(cfg),
  });
  if (!resp.ok) {
    throw new Error(await extractErrorMessage(resp));
  }
  return (await resp.json()) as DocumentListResponse;
}

export async function uploadDocumentFile(
  cfg: WorkspaceConfig,
  file: File
): Promise<DocumentItem> {
  const form = new FormData();
  form.append("file", file);
  const resp = await fetch(`${buildBaseUrl(cfg)}/v1/documents`, {
    method: "POST",
    headers: buildAuthHeaders(cfg),
    body: form,
  });
  if (!resp.ok) {
    throw new Error(await extractErrorMessage(resp));
  }
  return (await resp.json()) as DocumentItem;
}

export async function deleteDocumentById(
  cfg: WorkspaceConfig,
  documentId: string
): Promise<void> {
  const resp = await fetch(`${buildBaseUrl(cfg)}/v1/documents/${documentId}`, {
    method: "DELETE",
    headers: buildAuthHeaders(cfg),
  });
  if (!resp.ok) {
    throw new Error(await extractErrorMessage(resp));
  }
}

export async function fetchDocumentChunks(
  cfg: WorkspaceConfig,
  documentId: string,
  modality?: ChunkModality
): Promise<DocumentChunkListResponse> {
  const params = new URLSearchParams({ limit: "200" });
  if (modality) {
    params.set("modality", modality);
  }
  const resp = await fetch(
    `${buildBaseUrl(cfg)}/v1/documents/${documentId}/chunks?${params.toString()}`,
    { headers: buildAuthHeaders(cfg) }
  );
  if (!resp.ok) {
    throw new Error(await extractErrorMessage(resp));
  }
  return (await resp.json()) as DocumentChunkListResponse;
}

export async function fetchAssetObjectUrl(
  cfg: WorkspaceConfig,
  imageUrl: string,
  signal?: AbortSignal
): Promise<string> {
  const fullUrl = imageUrl.startsWith("http")
    ? imageUrl
    : `${buildBaseUrl(cfg)}${imageUrl}`;
  const resp = await fetch(fullUrl, {
    headers: buildAuthHeaders(cfg),
    signal,
  });
  if (!resp.ok) {
    throw new Error(await extractErrorMessage(resp));
  }
  const blob = await resp.blob();
  return URL.createObjectURL(blob);
}

export interface StreamQueryCallbacks {
  onRetrieval: (payload: {
    retrieval_debug: RetrievalDebug | null;
    sources: CitationItem[];
  }) => void;
  onToken: (delta: string) => void;
  onCitations: (citations: CitationItem[]) => void;
  onDone: (payload: {
    request_id: string | null;
    abstained: boolean;
    abstention_reason: string | null;
    usage: UsageMetrics;
    timings_ms: TimingsMs;
  }) => void;
  onError: (message: string) => void;
}

export async function streamRagQuery(
  cfg: WorkspaceConfig,
  requestBody: {
    query: string;
    retrieval_mode: RetrievalMode;
    provider: string | null;
    model: string | null;
    document_ids?: string[] | null;
    include_debug: boolean;
  },
  callbacks: StreamQueryCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const resp = await fetch(`${buildBaseUrl(cfg)}/v1/query/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...buildAuthHeaders(cfg),
    },
    body: JSON.stringify(requestBody),
    signal,
  });

  if (!resp.ok) {
    callbacks.onError(await extractErrorMessage(resp));
    return;
  }
  if (!resp.body) {
    callbacks.onError("Streaming response body is unavailable.");
    return;
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processEventBlock = (block: string): void => {
    const lines = block.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    const rawJson = dataLines.join("\n");
    const parsed = JSON.parse(rawJson) as Record<string, unknown>;

    if (eventName === "retrieval") {
      callbacks.onRetrieval(
        parsed as { retrieval_debug: RetrievalDebug | null; sources: CitationItem[] }
      );
    } else if (eventName === "token") {
      if (typeof parsed.delta === "string") {
        callbacks.onToken(parsed.delta);
      }
    } else if (eventName === "citations") {
      callbacks.onCitations((parsed.citations as CitationItem[]) ?? []);
    } else if (eventName === "done") {
      callbacks.onDone(
        parsed as {
          request_id: string | null;
          abstained: boolean;
          abstention_reason: string | null;
          usage: UsageMetrics;
          timings_ms: TimingsMs;
        }
      );
    } else if (eventName === "error") {
      callbacks.onError(String(parsed.message ?? "Upstream streaming error."));
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      if (part.trim()) {
        processEventBlock(part);
      }
    }
  }
  if (buffer.trim()) {
    processEventBlock(buffer);
  }
}
