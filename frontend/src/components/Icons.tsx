interface IconProps {
  className?: string;
}

export function UploadIcon({ className = "h-4 w-4" }: IconProps) {
  return (
    <svg
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      aria-hidden="true"
      className={className}
    >
      <path d="M8 10.5V2.5M4.5 5.75L8 2.25l3.5 3.5" strokeLinecap="square" />
      <path d="M2.5 10.5v2.75h11V10.5" strokeLinecap="square" />
    </svg>
  );
}

export function SearchIcon({ className = "h-3.5 w-3.5" }: IconProps) {
  return (
    <svg
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      aria-hidden="true"
      className={className}
    >
      <circle cx="7" cy="7" r="4.5" />
      <path d="M10.5 10.5L14 14" strokeLinecap="square" />
    </svg>
  );
}

export function SlidersIcon({ className = "h-4 w-4" }: IconProps) {
  return (
    <svg
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      aria-hidden="true"
      className={className}
    >
      <path d="M2 4h12M2 8h12M2 12h12" />
      <rect x="4" y="2.5" width="2.5" height="3" fill="currentColor" />
      <rect x="9.5" y="6.5" width="2.5" height="3" fill="currentColor" />
      <rect x="5.5" y="10.5" width="2.5" height="3" fill="currentColor" />
    </svg>
  );
}

export function ThemeIcon({ dark, className = "h-4 w-4" }: IconProps & { dark: boolean }) {
  if (dark) {
    return (
      <svg
        viewBox="0 0 16 16"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        aria-hidden="true"
        className={className}
      >
        <circle cx="8" cy="8" r="3" />
        <path d="M8 1.5v2M8 12.5v2M1.5 8h2M12.5 8h2M3.4 3.4l1.4 1.4M11.2 11.2l1.4 1.4M12.6 3.4l-1.4 1.4M4.8 11.2l-1.4 1.4" />
      </svg>
    );
  }
  return (
    <svg
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      aria-hidden="true"
      className={className}
    >
      <path d="M13 9.7A5.5 5.5 0 0 1 6.3 3a5.5 5.5 0 1 0 6.7 6.7Z" />
    </svg>
  );
}

export function RefreshIcon({ className = "h-3.5 w-3.5" }: IconProps) {
  return (
    <svg
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      aria-hidden="true"
      className={className}
    >
      <path d="M13.5 8a5.5 5.5 0 1 1-1.4-3.7" />
      <path d="M13.5 2.5v3h-3" strokeLinecap="square" />
    </svg>
  );
}

export function CopyIcon({ copied, className = "h-3.5 w-3.5" }: IconProps & { copied: boolean }) {
  if (copied) {
    return (
      <svg
        viewBox="0 0 16 16"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.75"
        aria-hidden="true"
        className={className}
      >
        <path d="M3 8.5l3.2 3.2L13 4.8" strokeLinecap="square" />
      </svg>
    );
  }
  return (
    <svg
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      aria-hidden="true"
      className={className}
    >
      <rect x="5" y="5" width="8.5" height="8.5" />
      <path d="M11 5V2.5H2.5V11H5" />
    </svg>
  );
}

export function TrashIcon({ className = "h-3.5 w-3.5" }: IconProps) {
  return (
    <svg
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      aria-hidden="true"
      className={className}
    >
      <path d="M2.5 4h11M6 4V2.5h4V4M4.2 4l.6 9.5h6.4l.6-9.5" />
    </svg>
  );
}

export function CloseIcon({ className = "h-4 w-4" }: IconProps) {
  return (
    <svg
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      aria-hidden="true"
      className={className}
    >
      <path d="M3.5 3.5l9 9M12.5 3.5l-9 9" strokeLinecap="square" />
    </svg>
  );
}

export function ChevronLeftIcon({ className = "h-3.5 w-3.5" }: IconProps) {
  return (
    <svg
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      aria-hidden="true"
      className={className}
    >
      <path d="M10 3.5L5.5 8l4.5 4.5" strokeLinecap="square" />
    </svg>
  );
}
