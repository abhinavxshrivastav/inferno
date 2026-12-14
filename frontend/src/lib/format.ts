/** Formatting helpers. */

/** The API stores naive UTC; stamp the Z so the browser does not read it as local time. */
export function parseUtc(value: string | null): Date | null {
  if (!value) return null;
  const hasZone = /(Z|[+-]\d{2}:?\d{2})$/.test(value);
  return new Date(hasZone ? value : `${value}Z`);
}

export function timeAgo(value: string | null): string {
  const date = parseUtc(value);
  if (!date) return "-";
  const seconds = Math.round((Date.now() - date.getTime()) / 1000);
  if (seconds < 60) return `${seconds}s ago`;
  if (seconds < 3600) return `${Math.round(seconds / 60)}m ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)}h ago`;
  return date.toLocaleDateString();
}

export const ms = (v: number | null | undefined, digits = 2) =>
  v == null ? "-" : v.toFixed(digits);

export const num = (v: number | null | undefined, digits = 0) =>
  v == null ? "-" : v.toLocaleString(undefined, { maximumFractionDigits: digits });

export const pct = (v: number | null | undefined, digits = 1) =>
  v == null ? "-" : `${(v * 100).toFixed(digits)}%`;

export const seconds = (msValue: number | null | undefined) =>
  msValue == null ? "-" : `${(msValue / 1000).toFixed(1)}s`;

export const configLabel = (r: { engine: string; precision: string; batch_size: number }) =>
  `${r.engine}/${r.precision}/bs${r.batch_size}`;
