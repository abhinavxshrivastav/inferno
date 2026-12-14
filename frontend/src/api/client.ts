/** Typed client for the Inferno control plane.
 *  Types mirror src/inferno/api/schemas.py - if one changes, change both. */

const BASE = import.meta.env.VITE_API_BASE ?? "/api/v1";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const body = await resp.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* response had no JSON body */
    }
    throw new Error(detail);
  }
  return resp.status === 204 ? (undefined as T) : ((await resp.json()) as T);
}

export interface ZooEntry {
  name: string;
  task: string;
  input_shape: number[];
  description: string;
}

export interface Model {
  id: string;
  name: string;
  source: string;
  task: string;
  input_name: string;
  input_shape: number[];
  dtype: string;
  pretrained: boolean;
  size_bytes: number | null;
  created_at: string;
}

export interface Progress {
  total: number;
  pending: number;
  running: number;
  succeeded: number;
  failed: number;
}

export interface Job {
  id: string;
  model_id: string;
  model_name: string | null;
  status: string;
  priority: number;
  device: string | null;
  progress: Progress;
  worker_id: string | null;
  error: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface Run {
  id: string;
  job_id: string;
  engine: string;
  precision: string;
  batch_size: number;
  status: string;
  build_time_ms: number | null;
  cache_hit: boolean | null;
  latency_p50_ms: number | null;
  latency_p90_ms: number | null;
  latency_p95_ms: number | null;
  latency_p99_ms: number | null;
  latency_mean_ms: number | null;
  latency_std_ms: number | null;
  latency_cv: number | null;
  throughput_items_s: number | null;
  launch_overhead_ratio: number | null;
  gpu_mem_peak_mb: number | null;
  gpu_mem_delta_mb: number | null;
  gpu_mem_framework_mb: number | null;
  gpu_util_mean: number | null;
  sm_clock_mean_mhz: number | null;
  temp_max_c: number | null;
  power_mean_w: number | null;
  energy_per_item_mj: number | null;
  fidelity_cosine: number | null;
  fidelity_max_abs_err: number | null;
  top1_agreement: number | null;
  warnings: string[];
  details: Record<string, unknown>;
  error: string | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface RunDetail extends Run {
  log_tail: string | null;
  latencies_ms: number[];
  telemetry: {
    t_ms?: number[];
    util_pct?: (number | null)[];
    mem_mb?: (number | null)[];
    sm_clock_mhz?: (number | null)[];
    temp_c?: (number | null)[];
    power_w?: (number | null)[];
    throttle_reasons?: string[];
  };
  per_repeat: Record<string, number>[];
}

export interface Candidate {
  id: string | null;
  label: string;
  engine: string;
  precision: string;
  batch_size: number;
  latency_p50_ms: number | null;
  latency_p99_ms: number | null;
  throughput_items_s: number | null;
  memory_mb: number | null;
  cosine: number | null;
  top1_agreement: number | null;
  cost_per_million_usd: number | null;
  build_time_ms: number | null;
  warnings: string[];
}

export interface Recommendation {
  chosen: Candidate | null;
  objective: string;
  rationale: string[];
  alternatives: Record<string, Candidate | null>;
  pareto: Candidate[];
  rejected: { label: string; id: string | null; reason: string }[];
  feasible_count: number;
  considered_count: number;
}

export interface EnvironmentInfo {
  id: string;
  fingerprint_hash: string;
  gpu_name: string | null;
  gpu_memory_mb: number | null;
  compute_capability: string | null;
  driver_version: string | null;
  cuda_version: string | null;
  torch_version: string | null;
  onnxruntime_version: string | null;
  tensorrt_version: string | null;
  os: string | null;
  is_wsl: boolean;
}

export interface Report {
  job: Job;
  model: Model;
  spec: Record<string, unknown>;
  runs: Run[];
  skipped: { engine: string; precision: string; batch_size: number; reason: string }[];
  recommendation: Recommendation | null;
  environment: EnvironmentInfo | null;
}

export interface NewBenchmark {
  model_id: string;
  engines: string[];
  precisions: string[];
  batch_sizes: number[];
  device: string;
  iters: number;
  repeats: number;
  warmup_iters: number;
  cooldown_s: number;
  constraints: {
    objective: string;
    max_p99_ms?: number | null;
    max_memory_mb?: number | null;
    min_cosine?: number | null;
    gpu_hourly_usd?: number | null;
  };
}

export const api = {
  zoo: () => req<ZooEntry[]>("/zoo"),
  models: () => req<Model[]>("/models"),
  createModel: (zoo_name: string, pretrained: boolean) =>
    req<Model>("/models", { method: "POST", body: JSON.stringify({ zoo_name, pretrained }) }),
  jobs: () => req<Job[]>("/benchmarks"),
  job: (id: string) => req<Job>(`/benchmarks/${id}`),
  report: (id: string) => req<Report>(`/benchmarks/${id}/report`),
  run: (id: string) => req<RunDetail>(`/runs/${id}`),
  createBenchmark: (body: NewBenchmark) =>
    req<{ job_id: string; run_count: number; skipped: unknown[] }>("/benchmarks", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  cancel: (id: string) => req<Job>(`/benchmarks/${id}/cancel`, { method: "POST" }),
  recommend: (id: string, constraints: Record<string, unknown>) =>
    req<Recommendation>(`/benchmarks/${id}/recommend`, {
      method: "POST",
      body: JSON.stringify({ constraints }),
    }),
  environments: () => req<EnvironmentInfo[]>("/environments"),
};
