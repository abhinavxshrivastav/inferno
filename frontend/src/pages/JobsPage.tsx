import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import { timeAgo } from "../lib/format";

export function JobsPage() {
  const { data: jobs, isLoading, error } = useQuery({
    queryKey: ["jobs"],
    queryFn: api.jobs,
    // Cheap poll: jobs move through states on the worker's schedule, not the user's.
    refetchInterval: 4000,
  });

  if (isLoading) return <p className="muted">Loading…</p>;
  if (error) return <div className="error-box">Could not reach the API: {String(error)}</div>;
  if (!jobs?.length) {
    return (
      <div className="empty">
        No benchmarks yet. <Link to="/new">Submit one</Link>, then start a worker with{" "}
        <code className="mono">inferno worker</code> on the machine with the GPU.
      </div>
    );
  }

  return (
    <div>
      <h2>Benchmarks</h2>
      <div className="table-wrap card">
        <table>
          <thead>
            <tr>
              <th>model</th>
              <th>device</th>
              <th>progress</th>
              <th>failed</th>
              <th>submitted</th>
              <th>status</th>
            </tr>
          </thead>
          <tbody>
            {jobs.map((job) => (
              <tr key={job.id}>
                <td>
                  <Link to={`/benchmarks/${job.id}`}>{job.model_name ?? job.model_id}</Link>
                </td>
                <td className="num">{job.device ?? "-"}</td>
                <td className="num">
                  {job.progress.succeeded}/{job.progress.total}
                </td>
                <td className="num">{job.progress.failed || "-"}</td>
                <td className="num">{timeAgo(job.created_at)}</td>
                <td>
                  <StatusBadge status={job.status} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
