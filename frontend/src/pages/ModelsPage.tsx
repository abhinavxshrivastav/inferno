import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../api/client";
import { timeAgo } from "../lib/format";

export function ModelsPage() {
  const qc = useQueryClient();
  const { data: zoo } = useQuery({ queryKey: ["zoo"], queryFn: api.zoo });
  const { data: models } = useQuery({ queryKey: ["models"], queryFn: api.models });
  const [selected, setSelected] = useState("resnet50");
  const [pretrained, setPretrained] = useState(true);

  const register = useMutation({
    mutationFn: () => api.createModel(selected, pretrained),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["models"] }),
  });

  return (
    <div>
      <h2>Models</h2>
      <div className="card">
        <h3>Register a model from the zoo</h3>
        <div className="row">
          <div style={{ minWidth: 240 }}>
            <label htmlFor="zoo">model</label>
            <select id="zoo" value={selected} onChange={(e) => setSelected(e.target.value)}>
              {zoo?.map((m) => (
                <option key={m.name} value={m.name}>
                  {m.name} - {m.description}
                </option>
              ))}
            </select>
          </div>
          <label className={`chip ${pretrained ? "on" : ""}`} style={{ alignSelf: "flex-end" }}>
            <input
              type="checkbox"
              checked={pretrained}
              onChange={(e) => setPretrained(e.target.checked)}
            />
            trained weights
          </label>
          <button
            style={{ alignSelf: "flex-end" }}
            onClick={() => register.mutate()}
            disabled={register.isPending}
          >
            {register.isPending ? "registering…" : "register"}
          </button>
        </div>
        <p className="chart-note">
          Random weights benchmark identically (same kernels, same shapes) and need no
          download - but they make accuracy and fidelity numbers meaningless.
        </p>
        {register.error && <div className="error-box">{String(register.error)}</div>}
      </div>

      <h2>Registered</h2>
      {models?.length ? (
        <div className="table-wrap card">
          <table>
            <thead>
              <tr>
                <th>name</th>
                <th>source</th>
                <th>task</th>
                <th>input</th>
                <th>weights</th>
                <th>added</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.id}>
                  <td>{m.name}</td>
                  <td className="num">{m.source}</td>
                  <td className="num">{m.task}</td>
                  <td className="num mono">{m.input_shape.join("×")}</td>
                  <td className="num">{m.pretrained ? "trained" : "random"}</td>
                  <td className="num">{timeAgo(m.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="empty">No models registered yet.</p>
      )}
    </div>
  );
}
