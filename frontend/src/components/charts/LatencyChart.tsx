import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Run } from "../../api/client";
import { configLabel, ms } from "../../lib/format";
import { axisProps, seriesColor, useChartTheme } from "./chartTheme";
import { TooltipBox } from "./Tooltip";

/** Latency per configuration, sorted fastest-first.
 *
 *  Horizontal bars because the category labels are long, and p99 rather than the mean
 *  because that is what a serving SLO is written against. p50 is drawn as a marker on
 *  the same bar so the gap between typical and tail latency is visible at a glance -
 *  a wide gap is the signal that something is stalling. */
export function LatencyChart({ runs, chosenId }: { runs: Run[]; chosenId?: string | null }) {
  const theme = useChartTheme();
  const data = runs
    .filter((r) => r.latency_p99_ms != null)
    .sort((a, b) => (a.latency_p99_ms ?? 0) - (b.latency_p99_ms ?? 0))
    .map((r) => ({
      label: configLabel(r),
      id: r.id,
      p50: r.latency_p50_ms ?? 0,
      p99: r.latency_p99_ms ?? 0,
      color: seriesColor(theme, r.engine, r.precision),
    }));

  if (!data.length) return <p className="empty">No latency measurements yet.</p>;

  return (
    <div>
      <h3>Latency (lower is better)</h3>
      <div className="chart" style={{ height: Math.max(220, data.length * 34 + 70) }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ left: 8, right: 44, top: 4, bottom: 24 }}>
            <CartesianGrid stroke={theme.grid} horizontal={false} />
            <XAxis
              type="number"
              {...axisProps(theme)}
              unit=" ms"
              label={{
                value: "p99 latency (ms)",
                position: "insideBottom",
                offset: -16,
                fill: theme.muted,
                fontSize: 11,
              }}
            />
            <YAxis type="category" dataKey="label" width={170} {...axisProps(theme)} />
            <Tooltip
              cursor={{ fill: theme.grid, opacity: 0.4 }}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const d = payload[0].payload as (typeof data)[number];
                return (
                  <TooltipBox
                    title={d.label}
                    rows={[
                      { label: "p50", value: `${ms(d.p50)} ms`, color: d.color },
                      { label: "p99", value: `${ms(d.p99)} ms`, color: d.color },
                      { label: "tail gap", value: `${ms(d.p99 - d.p50)} ms` },
                    ]}
                  />
                );
              }}
            />
            <Bar dataKey="p99" radius={[0, 4, 4, 0]} barSize={18} isAnimationActive={false}>
              {data.map((d) => (
                <Cell
                  key={d.id}
                  fill={d.color}
                  fillOpacity={chosenId && d.id !== chosenId ? 0.45 : 1}
                  stroke={d.id === chosenId ? theme.ink : "none"}
                  strokeWidth={d.id === chosenId ? 1.5 : 0}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <p className="chart-note">
        Bars show p99; hover for p50 and the tail gap. Colour identifies the runtime and
        precision, and is the same in every chart on this page.
      </p>
    </div>
  );
}
