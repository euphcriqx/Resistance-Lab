export const SEVERITY_COLORS: Record<string, string> = {
  Normal: '#16837b',
  'Early loose': '#d49400',
  'Moderate loose': '#e56626',
  'Severe loose': '#bd3043',
  'Faulty / Loose': '#bd3043',
};

export const SEVERITIES = ['Normal', 'Early loose', 'Moderate loose', 'Severe loose'];

export function fmt(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
  return Number(value).toFixed(digits);
}

export function pct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

export function esc(value: unknown): string {
  return String(value ?? '—')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  return String(error);
}

export function rangePair(text: string): [number, number] | null {
  const match = /^\s*(\d*\.?\d+)\s*[–-]\s*(\d*\.?\d+)\s*$/.exec(text);
  if (!match) return null;
  const low = Number(match[1]);
  const high = Number(match[2]);
  if (!Number.isFinite(low) || !Number.isFinite(high) || low < 0 || high <= low) return null;
  return [low, high];
}

export function findRangeOverlaps(ranges: { name: string; text: string }[]): string[] {
  const warnings: string[] = [];
  const parsed = ranges.map((range) => ({ name: range.name, bounds: rangePair(range.text) }));
  for (let index = 0; index < parsed.length; index += 1) {
    for (let other = index + 1; other < parsed.length; other += 1) {
      const left = parsed[index];
      const right = parsed[other];
      if (!left.bounds || !right.bounds) continue;
      const overlapLow = Math.max(left.bounds[0], right.bounds[0]);
      const overlapHigh = Math.min(left.bounds[1], right.bounds[1]);
      if (overlapLow <= overlapHigh) {
        warnings.push(
          `${left.name} and ${right.name} both include ${overlapLow.toFixed(3)}–${overlapHigh.toFixed(3)} Ω.`,
        );
      }
    }
  }
  return warnings;
}

export function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function formatTimestamp(value: string): string {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

export function shortHash(value: string | null | undefined): string {
  if (!value) return '—';
  return value.length > 12 ? `${value.slice(0, 12)}…` : value;
}
