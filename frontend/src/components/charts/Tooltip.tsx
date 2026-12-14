import type { TooltipProps } from "recharts";

interface Row {
  label: string;
  value: string;
  color?: string;
}

export function TooltipBox({ title, rows }: { title: string; rows: Row[] }) {
  return (
    <div className="tooltip">
      <div className="t-title">{title}</div>
      {rows.map((r) => (
        <div className="t-row" key={r.label}>
          <span>
            {r.color && <span className="swatch" style={{ background: r.color }} />}
            {r.label}
          </span>
          <span>{r.value}</span>
        </div>
      ))}
    </div>
  );
}

/** Generic Recharts tooltip: one row per visible series, in series colour. */
export function makeTooltip(format: (value: number, name: string) => string) {
  return function ChartTooltip({ active, payload, label }: TooltipProps<number, string>) {
    if (!active || !payload?.length) return null;
    return (
      <TooltipBox
        title={String(label)}
        rows={payload.map((p) => ({
          label: String(p.name),
          value: format(Number(p.value), String(p.name)),
          color: p.color,
        }))}
      />
    );
  };
}
