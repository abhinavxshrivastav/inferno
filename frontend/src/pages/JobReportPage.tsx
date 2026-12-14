import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, type Recommendation } from "../api/client";
import { ComparisonTable } from "../components/ComparisonTable";
import { RecommendationCard } from "../components/RecommendationCard";
import { StatusBadge } from "../components/StatusBadge";
import { LatencyChart } from "../components/charts/LatencyChart";
import { MemoryChart } from "../components/charts/MemoryChart";
import { TelemetryChart } from "../components/charts/TelemetryChart";
import { ThroughputChart } from "../components/charts/ThroughputChart";
import { configLabel, ms, num, seconds } from "../lib/format";

export function JobReportPage() {
  const { jobId } = useParams<{ jobId: string }>();
  const [selectedRun, setSelectedRun] = useState<string | null>(null);
  const [override, setOverride] = useState<Recommendation | null>(null);

  const { data: report, isLoading, error } = useQuery({
    queryKey: ["report", jobId],
    queryFn: () => api.report(jobId!),
    // Poll while there is still work in flight; stop once the job is settled.
    refetchInterval: (query) => {
      const status = query.state.data?.job.status;
      return status === "queued" || status === "running" ? 3000 : false;
    },
  });

  const runDetail = useQuery({
    queryKey: ["run", selectedRun],
    queryFn: () => api.run(selectedRun!),
    enabled: !!selectedRun,
  });

  const reRank = useMutation({
    mutationFn: (constraints: Record<string, unknown>) => api.recommend(jobId!, constraints),
    onSuccess: setOverride,
  });

  const cancel = useMutation({ mutationFn: () => api.cancel(jobId!) });

  if (isLoading) return <p className="muted">Loading…</p>;
  if (error) return <div className="error-box">{String(error)}</div>;
  if (!report) return null;

  const { job, model, runs, skipped, environment } = report;
  const done = runs.filter((r) => r.status === "succeeded");
  const active = job.status === "queued" || job.status === "running";
  const rec = override ?? report.recommendation;
  const chosenId = rec?.chosen?.id ?? null;
  const spec = report.spec as Record<string, number>;

  return (
    <div>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2 style={{ margin: "8px 0" }}>
          <Link to="/">Benchmarks</Link> / {model.name}{" "}
          <span className="muted small">on {job.device}</span>
        </h2>
        <div className="row">
          <StatusBadge status={job.status} />
          {active && (
            <button className="secondary" onClick={() => cancel.mutate()} disabled={cancel.isPending}>
              cancel
            </button>
          )}
        </div>
      </div>

      <div className="card row" style={{ justifyContent: "space-between" }}>
        <div className="stat">
          <span className="value">
            {job.progress.succeeded}/{job.progress.total}
          </span>
          <span className="label">runs completed{job.progress.failed ? ` · ${job.progress.failed} failed` : ""}</span>
        </div>
        <div className="stat">
          <span className="value">
            {spec.iters}×{spec.repeats}
          </span>
          <span className="label">timed iterations × repeats</span>
        </div>
        <div className="stat">
          <span className="value">{spec.warmup_iters}</span>
          <span className="label">warmup iterations</span>
        </div>
        <div className="stat">
          <span className="value">{environment?.gpu_name ?? job.device}</span>
          <span className="label">
            {environment
              ? `driver ${environment.driver_version ?? "?"} · torch ${environment.torch_version ?? "?"}${
                  environment.tensorrt_version ? ` · TRT ${environment.tensorrt_version}` : ""
                }`
              : "no environment reported yet"}
          </span>
        </div>
      </div>

      {active && (
        <p className="muted small" style={{ marginTop: 10 }}>
          Running. This page updates itself; a TensorRT build alone can take a few minutes.
        </p>
      )}
      {job.error && <div className="error-box">{job.error}</div>}

      <h2>Recommendation</h2>
      <RecommendationCard
        rec={rec}
        busy={reRank.isPending}
        onReRank={done.length ? (c) => reRank.mutate(c) : undefined}
      />

      {done.length > 0 && (
        <>
          <h2>Results</h2>
          <div className="card">
            <ComparisonTable
              runs={runs}
              chosenId={chosenId}
              selectedId={selectedRun}
              onSelect={(id) => setSelectedRun(id === selectedRun ? null : id)}
            />
            <p className="chart-note">Click a row for its GPU telemetry and per-iteration detail.</p>
          </div>

          {selectedRun && runDetail.data && (
            <div className="card" style={{ marginTop: 16 }}>
              <div className="row" style={{ justifyContent: "space-between" }}>
                <h3 style={{ margin: 0 }}>{configLabel(runDetail.data)}</h3>
                <button className="secondary" onClick={() => setSelectedRun(null)}>
                  close
                </button>
              </div>
              <div className="row" style={{ margin: "10px 0 16px" }}>
                <div className="stat">
                  <span className="value">{ms(runDetail.data.latency_p50_ms)} ms</span>
                  <span className="label">p50</span>
                </div>
                <div className="stat">
                  <span className="value">{ms(runDetail.data.latency_p99_ms)} ms</span>
                  <span className="label">p99</span>
                </div>
                <div className="stat">
                  <span className="value">{num(runDetail.data.throughput_items_s)}</span>
                  <span className="label">items/s</span>
                </div>
                <div className="stat">
                  <span className="value">{seconds(runDetail.data.build_time_ms)}</span>
                  <span className="label">
                    build{runDetail.data.cache_hit ? " (cached)" : ""}
                  </span>
                </div>
                {runDetail.data.launch_overhead_ratio != null && (
                  <div className="stat">
                    <span className="value">{runDetail.data.launch_overhead_ratio.toFixed(2)}×</span>
                    <span className="label">serial vs pipelined per-iteration</span>
                  </div>
                )}
              </div>
              {runDetail.data.warnings.map((w) => (
                <div className="warn" key={w}>
                  <span>{w}</span>
                </div>
              ))}
              <TelemetryChart run={runDetail.data} />
            </div>
          )}

          <div className="grid-charts" style={{ marginTop: 16 }}>
            <div className="card">
              <LatencyChart runs={done} chosenId={chosenId} />
            </div>
            <div className="card">
              <ThroughputChart runs={done} />
            </div>
            <div className="card">
              <MemoryChart runs={done} />
            </div>
          </div>
        </>
      )}

      {skipped.length > 0 && (
        <details style={{ marginTop: 20 }}>
          <summary className="muted small">{skipped.length} combination(s) not run</summary>
          <ul className="small muted">
            {skipped.map((s, i) => (
              <li key={i}>
                <span className="mono">
                  {s.engine}/{s.precision}/bs{s.batch_size}
                </span>{" "}
                - {s.reason}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
