import { useEffect, useState } from "react";
import { fetchAssetObjectUrl } from "../api";
import type { WorkspaceConfig } from "../types";

interface AuthenticatedImageProps {
  imageUrl: string;
  alt: string;
  config: WorkspaceConfig;
  className?: string;
  onExpand?: (resolvedSrc: string) => void;
}

export function AuthenticatedImage({
  imageUrl,
  alt,
  config,
  className = "",
  onExpand,
}: AuthenticatedImageProps) {
  const isDataUrl = imageUrl.startsWith("data:");
  const [src, setSrc] = useState<string | null>(isDataUrl ? imageUrl : null);
  const [loading, setLoading] = useState(!isDataUrl);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (isDataUrl) {
      setSrc(imageUrl);
      setLoading(false);
      setError(null);
      return;
    }

    const controller = new AbortController();
    let objectUrl: string | null = null;
    setLoading(true);
    setError(null);

    fetchAssetObjectUrl(config, imageUrl, controller.signal)
      .then((url) => {
        objectUrl = url;
        setSrc(url);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setError(err instanceof Error ? err.message : "Failed to load chart image.");
        setLoading(false);
      });

    return () => {
      controller.abort();
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
    };
  }, [imageUrl, isDataUrl, config.apiBaseUrl, config.tenantId, config.apiKey]);

  if (loading) {
    return (
      <div
        className={`flex aspect-[16/10] w-full items-center justify-center rounded border text-xs ${className}`}
        style={{
          borderColor: "var(--border-hairline)",
          backgroundColor: "var(--bg-rail)",
          color: "var(--text-muted)",
        }}
      >
        Loading original visual crop...
      </div>
    );
  }

  if (error || !src) {
    return (
      <div
        className={`flex aspect-[16/10] w-full items-center justify-center rounded border p-3 text-center text-xs ${className}`}
        style={{
          borderColor: "var(--border-hairline)",
          backgroundColor: "var(--bg-rail)",
          color: "var(--status-err)",
        }}
      >
        {error ?? "Visual asset unavailable."}
      </div>
    );
  }

  const imageElement = (
    <img
      src={src}
      alt={alt}
      width={640}
      height={400}
      className={`aspect-[16/10] w-full rounded border object-contain bg-white ${className}`}
      style={{ borderColor: "var(--border-hairline)" }}
    />
  );

  if (!onExpand) {
    return imageElement;
  }

  return (
    <button
      type="button"
      onClick={() => onExpand(src)}
      className="group relative block w-full text-left"
      aria-label={`Open full-size view of ${alt}`}
    >
      {imageElement}
      <span
        className="mt-1.5 inline-flex items-center gap-1 text-xs font-medium underline underline-offset-2"
        style={{ color: "var(--accent)" }}
      >
        Inspect full-resolution visual crop
      </span>
    </button>
  );
}
