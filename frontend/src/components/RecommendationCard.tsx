import { useState } from "react";
import type { Recommendation } from "../api/client";
import { ms, num } from "../lib/format";

/** The recommendation, with its reasoning and its rejects.
 *
 *  The "what if" row re-ranks measurements that already exist - no GPU work, instant
 *  answer - which is the whole point of storing the runs rather than just a winner. */
export function RecommendationCard({
  rec,
  onReRank,
  busy,
}: {
  rec: Recommendation | null;
  onReRank?: (constraints: Record<string, unknown>) => void;
  busy?: boolean;
}) {
  const [objective, setObjective] = useState("throughput");
  const [maxP99, setMaxP99] = useState<string>("");
  const [price, setPrice] = useState<string>("");

  if (!rec) {
    return <p className="empty">No recommendation yet - it appears when the job finishes.</p>;
  }

  const chosen = rec.chosen;
  return (
    <div className="rec">
      {chosen ? (
        <>
          <div className="muted small">recommended configuration</div>
          <div className="headline">{chosen.label}</div>
          <div className="row" style={{ marginTop: 10 }}>
            <div className="stat">
              <span className="value">{ms(chosen.latency_p99_ms)} ms</span>
              <span className="label">p99 latency</span>
            </div>
            <div className="stat">
              <span className="value">{num(chosen.throughput_items_s)}</span>
              <span className="label">items / second</span>
            </div>
            {chosen.memory_mb != null && (
              <div className="stat">
                <span className="value">{num(chosen.memory_mb)} MB</span>
                <span className="label">GPU memory</span>
              </div>
            )}
            {chosen.cost_per_million_usd != null && (
              <div className="stat">
                <span className="value">${chosen.cost_per_million_usd.toFixed(2)}</span>
                <span className="label">per 1M inferences</span>
              </div>
            )}
          </div>
        </>
      ) : (
        <div className="headline">No configuration met the constraints</div>
      )}

      <ul>
        {rec.rationale.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>

      {chosen?.warnings?.map((w) => (
        <div className="warn" key={w}>
          <span>{w}</span>
        </div>
      ))}

      <div className="alts">
        {Object.entries(rec.alternatives)
          .filter(([, v]) => v)
          .map(([name, v]) => (
            <span key={name}>
              <strong>{name.replace(/_/g, " ")}:</strong> {v!.label}
            </span>
          ))}
      </div>

      {onReRank && (
        <div style={{ marginTop: 16, borderTop: "1px solid var(--border)", paddingTop: 12 }}>
          <h3>What if your constraints were different?</h3>
          <div className="row">
            <div style={{ minWidth: 150 }}>
              <label htmlFor="objective">optimise for</label>
              <select id="objective" value={objective} onChange={(e) => setObjective(e.target.value)}>
                <option value="throughput">throughput</option>
                <option value="latency">latency</option>
                <option value="memory">memory</option>
                <option value="cost">cost</option>
              </select>
            </div>
            <div style={{ width: 140 }}>
              <label htmlFor="p99">max p99 (ms)</label>
              <input
                id="p99"
                type="number"
                placeholder="none"
                value={maxP99}
                onChange={(e) => setMaxP99(e.target.value)}
              />
            </div>
            <div style={{ width: 150 }}>
              <label htmlFor="price">GPU $/hour</label>
              <input
                id="price"
                type="number"
                step="0.01"
                placeholder="none"
                value={price}
                onChange={(e) => setPrice(e.target.value)}
              />
            </div>
            <button
              style={{ alignSelf: "flex-end" }}
              disabled={busy}
              onClick={() =>
                onReRank({
                  objective,
                  max_p99_ms: maxP99 ? Number(maxP99) : null,
                  gpu_hourly_usd: price ? Number(price) : null,
                  min_cosine: 0.99,
                })
              }
            >
              {busy ? "ranking..." : "re-rank"}
            </button>
          </div>
        </div>
      )}

      {rec.rejected.length > 0 && (
        <details style={{ marginTop: 12 }}>
          <summary className="muted small">
            {rec.rejected.length} configuration(s) rejected by the constraints
          </summary>
          <ul className="small">
            {rec.rejected.map((r) => (
              <li key={r.label}>
                <span className="mono">{r.label}</span> - {r.reason}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
