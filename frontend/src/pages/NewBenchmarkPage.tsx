import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api/client";

const ENGINES = ["pytorch", "onnxruntime", "tensorrt"];
const PRECISIONS = ["fp32", "tf32", "fp16"];
const BATCHES = [1, 2, 4, 8, 16, 32, 64];

function Toggle({
  label,
  on,
  onChange,
  hint,
}: {
  label: string;
  on: boolean;
  onChange: (v: boolean) => void;
  hint?: string;
}) {
  return (
    <label className={`chip ${on ? "on" : ""}`} title={hint}>
      <input type="checkbox" checked={on} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}

export function NewBenchmarkPage() {
  const navigate = useNavigate();
  const { data: models } = useQuery({ queryKey: ["models"], queryFn: api.models });

  const [modelId, setModelId] = useState("");
  const [engines, setEngines] = useState<string[]>(ENGINES);
  const [precisions, setPrecisions] = useState<string[]>(["fp32", "fp16"]);
  const [batches, setBatches] = useState<number[]>([1, 8, 16, 32]);
  const [device, setDevice] = useState("cuda");
  const [iters, setIters] = useState(300);
  const [repeats, setRepeats] = useState(3);
  const [warmup, setWarmup] = useState(50);
  const [cooldown, setCooldown] = useState(0);
  const [objective, setObjective] = useState("throughput");
  const [maxP99, setMaxP99] = useState("");

  const selected = modelId || models?.[0]?.id || "";

  const submit = useMutation({
    mutationFn: () =>
      api.createBenchmark({
        model_id: selected,
        engines,
        precisions,
        batch_sizes: batches,
        device,
        iters,
        repeats,
        warmup_iters: warmup,
        cooldown_s: cooldown,
        constraints: {
          objective,
          max_p99_ms: maxP99 ? Number(maxP99) : null,
          min_cosine: 0.99,
        },
      }),
    onSuccess: (data) => navigate(`/benchmarks/${data.job_id}`),
  });

  const cells = engines.length * precisions.length * batches.length;

  if (!models?.length) {
    return (
      <div className="empty">
        Register a model first on the <a href="/models">Models</a> page.
      </div>
    );
  }

  return (
    <div>
      <h2>New benchmark</h2>
      <p className="lede">
        Every combination below becomes one isolated run: a fresh process, its own CUDA
        context, and its own memory baseline.
      </p>

      <div className="card">
        <fieldset>
          <label htmlFor="model">model</label>
          <select id="model" value={selected} onChange={(e) => setModelId(e.target.value)}>
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name} ({m.pretrained ? "trained" : "random"} weights, {m.input_shape.join("×")})
              </option>
            ))}
          </select>
        </fieldset>

        <fieldset>
          <label>runtimes</label>
          <div className="chips">
            {ENGINES.map((e) => (
              <Toggle
                key={e}
                label={e}
                on={engines.includes(e)}
                onChange={(on) => setEngines(on ? [...engines, e] : engines.filter((x) => x !== e))}
              />
            ))}
          </div>
        </fieldset>

        <fieldset>
          <label>precisions</label>
          <div className="chips">
            {PRECISIONS.map((p) => (
              <Toggle
                key={p}
                label={p}
                hint={
                  p === "fp32"
                    ? "strict FP32: TF32 is disabled in every runtime so the baseline is honest"
                    : p === "tf32"
                      ? "TF32: what 'FP32' silently means by default on Ampere and newer"
                      : "FP16: half the bytes moved, and Tensor Core maths"
                }
                on={precisions.includes(p)}
                onChange={(on) =>
                  setPrecisions(on ? [...precisions, p] : precisions.filter((x) => x !== p))
                }
              />
            ))}
          </div>
        </fieldset>

        <fieldset>
          <label>batch sizes</label>
          <div className="chips">
            {BATCHES.map((b) => (
              <Toggle
                key={b}
                label={String(b)}
                on={batches.includes(b)}
                onChange={(on) =>
                  setBatches(
                    on ? [...batches, b].sort((x, y) => x - y) : batches.filter((x) => x !== b),
                  )
                }
              />
            ))}
          </div>
        </fieldset>

        <div className="row">
          <div style={{ width: 120 }}>
            <label htmlFor="device">device</label>
            <select id="device" value={device} onChange={(e) => setDevice(e.target.value)}>
              <option value="cuda">cuda</option>
              <option value="cpu">cpu</option>
            </select>
          </div>
          <div style={{ width: 110 }}>
            <label htmlFor="iters">iterations</label>
            <input id="iters" type="number" value={iters} onChange={(e) => setIters(+e.target.value)} />
          </div>
          <div style={{ width: 100 }}>
            <label htmlFor="repeats">repeats</label>
            <input id="repeats" type="number" value={repeats} onChange={(e) => setRepeats(+e.target.value)} />
          </div>
          <div style={{ width: 110 }}>
            <label htmlFor="warmup">warmup</label>
            <input id="warmup" type="number" value={warmup} onChange={(e) => setWarmup(+e.target.value)} />
          </div>
          <div style={{ width: 130 }}>
            <label htmlFor="cooldown">cooldown (s)</label>
            <input
              id="cooldown"
              type="number"
              value={cooldown}
              onChange={(e) => setCooldown(+e.target.value)}
            />
          </div>
        </div>
        <p className="chart-note">
          On a laptop GPU, a few seconds of cooldown between repeats keeps thermal drift
          from turning into a fake "slower" result for whatever ran last.
        </p>

        <div className="row" style={{ marginTop: 12 }}>
          <div style={{ width: 160 }}>
            <label htmlFor="objective">optimise for</label>
            <select id="objective" value={objective} onChange={(e) => setObjective(e.target.value)}>
              <option value="throughput">throughput</option>
              <option value="latency">latency</option>
              <option value="memory">memory</option>
            </select>
          </div>
          <div style={{ width: 150 }}>
            <label htmlFor="slo">max p99 (ms)</label>
            <input
              id="slo"
              type="number"
              placeholder="no limit"
              value={maxP99}
              onChange={(e) => setMaxP99(e.target.value)}
            />
          </div>
        </div>

        <div className="row" style={{ marginTop: 18 }}>
          <button onClick={() => submit.mutate()} disabled={submit.isPending || cells === 0}>
            {submit.isPending ? "submitting…" : `Queue ${cells} run${cells === 1 ? "" : "s"}`}
          </button>
          <span className="muted small">
            Unsupported combinations (TensorRT on CPU, FP16 on CPU…) are skipped with a
            reason rather than dropped.
          </span>
        </div>
        {submit.error && <div className="error-box">{String(submit.error)}</div>}
      </div>
    </div>
  );
}
