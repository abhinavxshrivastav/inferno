import type { Run } from "../api/client";
import { configLabel, ms, num, pct, seconds } from "../lib/format";
import { seriesColor, useChartTheme } from "./charts/chartTheme";
import { StatusBadge } from "./StatusBadge";

/** The table is not a fallback for the charts - it is the accessible, exact view of the
 *  same numbers, and the only place the fidelity and noise columns are readable. */
export function ComparisonTable({
  runs,
  chosenId,
  onSelect,
  selectedId,
}: {
  runs: Run[];
  chosenId?: string | null;
  onSelect?: (id: string) => void;
  selectedId?: string | null;
}) {
  const theme = useChartTheme();
  const sorted = [...runs].sort(
    (a, b) => (b.throughput_items_s ?? -1) - (a.throughput_items_s ?? -1),
  );

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>configuration</th>
            <th>p50 ms</th>
            <th>p99 ms</th>
            <th>items/s</th>
            <th>GPU MB</th>
            <th>cosine</th>
            <th>top-1</th>
            <th>CV</th>
            <th>build</th>
            <th>status</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((r) => (
            <tr
              key={r.id}
              className={r.id === chosenId ? "chosen" : r.id === selectedId ? "selected" : ""}
              onClick={() => onSelect?.(r.id)}
              style={{ cursor: onSelect ? "pointer" : undefined }}
            >
              <td>
                <span
                  className="swatch"
                  style={{ background: seriesColor(theme, r.engine, r.precision) }}
                />
                {configLabel(r)}
                {r.id === chosenId && <strong> ← recommended</strong>}
                {r.warnings?.length > 0 && (
                  <span className="muted small" title={r.warnings.join("\n")}>
                    {" "}
                    ⚠ {r.warnings.length}
                  </span>
                )}
              </td>
              <td className="num">{ms(r.latency_p50_ms)}</td>
              <td className="num">{ms(r.latency_p99_ms)}</td>
              <td className="num">{num(r.throughput_items_s)}</td>
              <td className="num">{num(r.gpu_mem_delta_mb ?? r.gpu_mem_peak_mb)}</td>
              <td className="num">{r.fidelity_cosine == null ? "-" : r.fidelity_cosine.toFixed(5)}</td>
              <td className="num">{pct(r.top1_agreement)}</td>
              <td className="num">{r.latency_cv == null ? "-" : pct(r.latency_cv)}</td>
              <td className="num">{seconds(r.build_time_ms)}</td>
              <td>
                <StatusBadge status={r.status} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {sorted.some((r) => r.error) && (
        <div style={{ marginTop: 12 }}>
          {sorted
            .filter((r) => r.error)
            .map((r) => (
              <div className="error-box" key={r.id} style={{ marginBottom: 6 }}>
                <strong>{configLabel(r)}</strong>: {r.error}
              </div>
            ))}
        </div>
      )}
    </div>
  );
}
