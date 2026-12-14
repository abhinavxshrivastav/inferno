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
import { configLabel, num } from "../../lib/format";
import { axisProps, seriesColor, useChartTheme } from "./chartTheme";
import { TooltipBox } from "./Tooltip";

/** Peak GPU memory per configuration.
 *
 *  Measured at the device level (NVML) inside an isolated process, as the rise above the
 *  pre-CUDA baseline. It therefore includes the CUDA context, which a real deployment
 *  also pays for - and it is comparable across runtimes, which a framework's own
 *  allocator counter is not. */
export function MemoryChart({ runs }: { runs: Run[] }) {
  const theme = useChartTheme();
  const data = runs
    .map((r) => ({
      label: configLabel(r),
      id: r.id,
      mb: r.gpu_mem_delta_mb ?? r.gpu_mem_peak_mb ?? r.gpu_mem_framework_mb,
      color: seriesColor(theme, r.engine, r.precision),
    }))
    .filter((d): d is { label: string; id: string; mb: number; color: string } => d.mb != null)
    .sort((a, b) => a.mb - b.mb);

  if (!data.length) {
    return (
      <p className="empty">
        No GPU memory data. NVML reports nothing on a CPU run, and cannot report
        per-process memory under WSL2.
      </p>
    );
  }

  return (
    <div>
      <h3>Peak GPU memory (lower is better)</h3>
      <div className="chart" style={{ height: Math.max(200, data.length * 34 + 40) }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ left: 8, right: 40, top: 4 }}>
            <CartesianGrid stroke={theme.grid} horizontal={false} />
            <XAxis type="number" {...axisProps(theme)} unit=" MB" />
            <YAxis type="category" dataKey="label" width={170} {...axisProps(theme)} />
            <Tooltip
              cursor={{ fill: theme.grid, opacity: 0.4 }}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const d = payload[0].payload as (typeof data)[number];
                return (
                  <TooltipBox
                    title={d.label}
                    rows={[{ label: "peak device memory", value: `${num(d.mb)} MB`, color: d.color }]}
                  />
                );
              }}
            />
            <Bar dataKey="mb" radius={[0, 4, 4, 0]} barSize={18} isAnimationActive={false}>
              {data.map((d) => (
                <Cell key={d.id} fill={d.color} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
