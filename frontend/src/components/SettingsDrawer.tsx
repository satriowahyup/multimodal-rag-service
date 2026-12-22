import { useEffect, useState } from "react";
import type { WorkspaceConfig } from "../types";
import { CloseIcon } from "./Icons";

interface SettingsDrawerProps {
  open: boolean;
  config: WorkspaceConfig;
  onClose: () => void;
  onSave: (next: WorkspaceConfig) => void;
}

export function SettingsDrawer({ open, config, onClose, onSave }: SettingsDrawerProps) {
  const [tenantId, setTenantId] = useState(config.tenantId);
  const [apiKey, setApiKey] = useState(config.apiKey);
  const [apiBaseUrl, setApiBaseUrl] = useState(config.apiBaseUrl);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setTenantId(config.tenantId);
      setApiKey(config.apiKey);
      setApiBaseUrl(config.apiBaseUrl);
      setError(null);
    }
  }, [open, config]);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    const cleanedTenant = tenantId.trim() || "default";
    if (!/^[A-Za-z0-9_-]{1,128}$/.test(cleanedTenant)) {
      setError("X-Tenant-ID must contain only letters, digits, underscores, or hyphens.");
      return;
    }
    onSave({
      tenantId: cleanedTenant,
      apiKey: apiKey.trim(),
      apiBaseUrl: apiBaseUrl.trim(),
    });
    onClose();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="workspace-settings-title"
      className="fixed inset-0 z-50 flex justify-end bg-black/50"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="workbench-surface flex h-full w-full max-w-md flex-col border-l p-5"
        style={{ boxShadow: "var(--shadow-modal)" }}
      >
        <div
          className="flex items-center justify-between border-b pb-3.5"
          style={{ borderColor: "var(--border-hairline)" }}
        >
          <div>
            <h2 id="workspace-settings-title" className="text-lg font-semibold">
              Workspace & Auth Settings
            </h2>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>
              Row-level tenant isolation and optional API key headers
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="btn-secondary inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded"
            aria-label="Close workspace settings"
          >
            <CloseIcon />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-5 flex flex-1 flex-col gap-4">
          <div>
            <label htmlFor="tenant-id-input" className="mb-1 block text-xs font-semibold">
              Workspace Tenant (X-Tenant-ID)
            </label>
            <input
              id="tenant-id-input"
              type="text"
              value={tenantId}
              onChange={(e) => setTenantId(e.target.value)}
              placeholder="default"
              className="workbench-surface font-telemetry min-h-[44px] w-full rounded-md border px-3 text-sm"
            />
            <p className="mt-1 text-[11px]" style={{ color: "var(--text-muted)" }}>
              Strictly partitions uploads, Hybrid RRF retrieval, and /v1/assets lookups.
            </p>
          </div>

          <div>
            <label htmlFor="api-key-input" className="mb-1 block text-xs font-semibold">
              Optional API Key (X-API-Key)
            </label>
            <input
              id="api-key-input"
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="Leave blank when API_KEYS is unset"
              className="workbench-surface font-telemetry min-h-[44px] w-full rounded-md border px-3 text-sm"
            />
          </div>

          <div>
            <label htmlFor="api-base-url-input" className="mb-1 block text-xs font-semibold">
              API Base URL Override
            </label>
            <input
              id="api-base-url-input"
              type="text"
              value={apiBaseUrl}
              onChange={(e) => setApiBaseUrl(e.target.value)}
              placeholder="Blank uses same-origin proxy (/v1/*)"
              className="workbench-surface font-telemetry min-h-[44px] w-full rounded-md border px-3 text-sm"
            />
          </div>

          {error && (
            <p role="alert" className="text-xs font-medium" style={{ color: "var(--status-err)" }}>
              {error}
            </p>
          )}

          <div className="mt-auto flex items-center gap-2 pt-4">
            <button
              type="button"
              onClick={onClose}
              className="btn-secondary min-h-[44px] flex-1 rounded-md px-4 text-xs font-semibold"
            >
              Cancel
            </button>
            <button
              type="submit"
              className="btn-primary min-h-[44px] flex-1 rounded-md px-4 text-xs font-semibold"
            >
              Apply Settings
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
