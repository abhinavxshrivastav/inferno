import { useQuery } from "@tanstack/react-query";
import { NavLink, Route, Routes } from "react-router-dom";
import { api } from "./api/client";
import { JobReportPage } from "./pages/JobReportPage";
import { JobsPage } from "./pages/JobsPage";
import { ModelsPage } from "./pages/ModelsPage";
import { NewBenchmarkPage } from "./pages/NewBenchmarkPage";

function EnvBadge() {
  const { data } = useQuery({ queryKey: ["environments"], queryFn: api.environments });
  const env = data?.[0];
  if (!env) return <span className="env">no worker has reported in yet</span>;
  return (
    <span className="env" title={`fingerprint ${env.fingerprint_hash}`}>
      {env.gpu_name ?? "CPU"}
      {env.driver_version ? ` · driver ${env.driver_version}` : ""}
      {env.tensorrt_version ? ` · TRT ${env.tensorrt_version}` : ""}
      {env.is_wsl ? " · WSL2" : ""}
    </span>
  );
}

export default function App() {
  return (
    <div className="app">
      <header className="top">
        <h1>Inferno</h1>
        <nav>
          <NavLink to="/" end className={({ isActive }) => (isActive ? "active" : "")}>
            Benchmarks
          </NavLink>
          <NavLink to="/new" className={({ isActive }) => (isActive ? "active" : "")}>
            New
          </NavLink>
          <NavLink to="/models" className={({ isActive }) => (isActive ? "active" : "")}>
            Models
          </NavLink>
        </nav>
        <div className="spacer" />
        <EnvBadge />
      </header>
      <Routes>
        <Route path="/" element={<JobsPage />} />
        <Route path="/new" element={<NewBenchmarkPage />} />
        <Route path="/models" element={<ModelsPage />} />
        <Route path="/benchmarks/:jobId" element={<JobReportPage />} />
      </Routes>
    </div>
  );
}
