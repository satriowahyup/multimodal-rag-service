interface MarkdownTableProps {
  markdown: string;
}

function splitRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return trimmed.split("|").map((cell) => cell.replace(/\\\|/g, "|").trim());
}

export function MarkdownTable({ markdown }: MarkdownTableProps) {
  const lines = markdown
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  if (lines.length < 2 || !lines[0].includes("|")) {
    return (
      <pre
        className="overflow-x-auto whitespace-pre-wrap rounded border p-2.5 text-xs font-telemetry"
        style={{
          borderColor: "var(--border-hairline)",
          backgroundColor: "var(--bg-rail)",
        }}
      >
        {markdown}
      </pre>
    );
  }

  const headers = splitRow(lines[0]);
  const startRow = /^\|?[\s:-]+\|/.test(lines[1]) ? 2 : 1;
  const rows = lines.slice(startRow).map(splitRow);

  return (
    <div
      className="overflow-x-auto rounded border"
      style={{ borderColor: "var(--border-hairline)" }}
    >
      <table className="w-full border-collapse text-left text-xs">
        <thead style={{ backgroundColor: "var(--bg-rail)" }}>
          <tr>
            {headers.map((head, idx) => (
              <th
                key={`${head}-${idx}`}
                className="border-b px-2.5 py-2 font-semibold whitespace-nowrap"
                style={{ borderColor: "var(--border-hairline)" }}
              >
                {head}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((cells, rIdx) => (
            <tr
              key={rIdx}
              className="border-b last:border-b-0"
              style={{ borderColor: "var(--border-hairline)" }}
            >
              {headers.map((_, cIdx) => (
                <td key={cIdx} className="px-2.5 py-1.5 align-top font-telemetry">
                  {cells[cIdx] ?? ""}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
