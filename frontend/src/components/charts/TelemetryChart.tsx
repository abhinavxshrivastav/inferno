import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { RunDetail } from "../../api/client";
import { axisProps, useChartTheme } from "./chartTheme";
import { TooltipBox } from "./Tooltip";

/** GPU telemetry during the measured phases, as small multiples.
 *
 *  Small multiples rather than one chart with several y-axes: utilisation is a
 *  percentage, clock is MHz, power is watts. Overlaying them on two scales would let the
 *  reader "see" correlations that are an artefact of where the axes were placed.
 *
 *  Read utilisation as "was the GPU idle?", not "was the GPU efficient?" - NVML reports
 *  the fraction of time at least one kernel was resident, so a small kernel looping
 *  forever also reads 100%. The clock panel is the one that catches thermal throttling. */
const PANELS = [
  { key: "util_pct", title: "GPU utilisation", unit: "%", slot: 0 },
  { key: "sm_clock_mhz", title: "SM clock", unit: " MHz", slot: 2 },
  { key: "power_w", title: "Power draw", unit: " W", slot: 3 },
  { key: "temp_c", title: "Temperature", unit: " °C", slot: 1 },
] as const;

export function TelemetryChart({ run }: { run: RunDetail }) {
  const theme = useChartTheme();
  const t = run.telemetry?.t_ms ?? [];
  if (!t.length) {
    return (
      <p className="chart-note">
        No GPU telemetry for this run (NVML is unavailable on CPU runs and in some WSL2
        configurations).
      </p>
    );
  }

  const panels = PANELS.filter((p) => {
    const series = run.telemetry?.[p.key] as (number | null)[] | undefined;
    return series?.some((v) => v != null);
  });

  return (
    <div>
      <div className="grid-2">
        {panels.map((panel) => {
          const values = (run.telemetry?.[panel.key] ?? []) as (number | null)[];
          const data = t.map((time, i) => ({ t: Math.round(time), v: values[i] ?? null }));
          return (
            <div key={panel.key}>
              <h3>
                {panel.title} <span className="muted">({panel.unit.trim()})</span>
              </h3>
              <div className="chart" style={{ height: 150 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={data} margin={{ left: 0, right: 8, top: 4, bottom: 4 }}>
                    <CartesianGrid stroke={theme.grid} vertical={false} />
                    <XAxis dataKey="t" {...axisProps(theme)} unit=" ms" minTickGap={40} />
                    <YAxis {...axisProps(theme)} width={44} domain={["auto", "auto"]} />
                    <Tooltip
                      cursor={{ stroke: theme.baseline, strokeWidth: 1 }}
                      content={({ active, payload, label }) => {
                        if (!active || !payload?.length) return null;
                        return (
                          <TooltipBox
                            title={`${label} ms into the run`}
                            rows={[
                              {
                                label: panel.title,
                                value: `${Number(payload[0].value).toFixed(0)}${panel.unit}`,
                                color: theme.series[panel.slot],
                              },
                            ]}
                          />
                        );
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="v"
                      name={panel.title}
                      stroke={theme.series[panel.slot]}
                      strokeWidth={2}
                      dot={false}
                      connectNulls
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          );
        })}
      </div>
      {run.telemetry?.throttle_reasons?.length ? (
        <div className="warn">
          <span>Throttling reported by the driver: {run.telemetry.throttle_reasons.join(", ")}</span>
        </div>
      ) : null}
    </div>
  );
}
