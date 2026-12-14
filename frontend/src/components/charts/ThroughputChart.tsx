import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Run } from "../../api/client";
import { num } from "../../lib/format";
import { axisProps, seriesColor, useChartTheme } from "./chartTheme";
import { TooltipBox } from "./Tooltip";

/** Throughput against batch size, one line per runtime+precision.
 *
 *  This is the chart that answers "how big should my batches be?". Throughput climbs
 *  while larger batches give the GPU more work per kernel launch, then flattens when the
 *  hardware saturates - the knee is the useful batch size. A line that flattens early is
 *  memory-bandwidth or launch bound, not compute bound. */
export function ThroughputChart({ runs }: { runs: Run[] }) {
  const theme = useChartTheme();
  const batches = [...new Set(runs.map((r) => r.batch_size))].sort((a, b) => a - b);
  const seriesKeys = [...new Set(runs.map((r) => `${r.engine}|${r.precision}`))].sort();

  const data = batches.map((b) => {
    const row: Record<string, number | string> = { batch: b };
    for (const key of seriesKeys) {
      const [engine, precision] = key.split("|");
      const run = runs.find(
        (r) => r.batch_size === b && r.engine === engine && r.precision === precision,
      );
      if (run?.throughput_items_s != null) row[key] = run.throughput_items_s;
    }
    return row;
  });

  if (!seriesKeys.length || batches.length < 2) {
    return (
      <p className="empty">
        Sweep at least two batch sizes to see where throughput stops improving.
      </p>
    );
  }

  return (
    <div>
      <h3>Throughput vs batch size (higher is better)</h3>
      <div className="legend">
        {seriesKeys.map((key) => {
          const [engine, precision] = key.split("|");
          return (
            <span key={key}>
              <span className="swatch" style={{ background: seriesColor(theme, engine, precision) }} />
              {engine}/{precision}
            </span>
          );
        })}
      </div>
      <div className="chart">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ left: 8, right: 16, top: 8, bottom: 16 }}>
            <CartesianGrid stroke={theme.grid} vertical={false} />
            <XAxis
              dataKey="batch"
              {...axisProps(theme)}
              label={{ value: "batch size", position: "insideBottom", offset: -8, fill: theme.muted, fontSize: 11 }}
            />
            <YAxis
              {...axisProps(theme)}
              label={{ value: "items / s", angle: -90, position: "insideLeft", fill: theme.muted, fontSize: 11 }}
            />
            <Tooltip
              cursor={{ stroke: theme.baseline, strokeWidth: 1 }}
              content={({ active, payload, label }) => {
                if (!active || !payload?.length) return null;
                return (
                  <TooltipBox
                    title={`batch ${label}`}
                    rows={payload
                      .slice()
                      .sort((a, b) => Number(b.value) - Number(a.value))
                      .map((p) => ({
                        label: String(p.name).replace("|", "/"),
                        value: `${num(Number(p.value))} items/s`,
                        color: p.color,
                      }))}
                  />
                );
              }}
            />
            {seriesKeys.map((key) => {
              const [engine, precision] = key.split("|");
              return (
                <Line
                  key={key}
                  type="monotone"
                  dataKey={key}
                  name={`${engine}/${precision}`}
                  stroke={seriesColor(theme, engine, precision)}
                  strokeWidth={2}
                  dot={{ r: 4, strokeWidth: 0 }}
                  activeDot={{ r: 6 }}
                  connectNulls
                  isAnimationActive={false}
                />
              );
            })}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
