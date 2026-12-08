import type { ReactNode } from "react";
import { NavLink } from "react-router-dom";
import type { HealthResponse } from "../api/types";
import { useHealth } from "../hooks/useApi";

const NAV = [
  { to: "/", label: "Predict", end: true },
  { to: "/history", label: "History" },
  { to: "/benchmark", label: "Model comparison" },
  { to: "/project", label: "About" },
];

function BackendStatus({ health }: { health: HealthResponse | null }) {
  if (!health) return <span className="chip">connecting…</span>;
  const demo = health.predictor.demo_mode;
  return (
    <span className="chip" title={health.predictor.disclaimer}>
      <span className={`h-2 w-2 rounded-full ${demo ? "bg-amber-400" : "bg-scan-400"}`} />
      {health.status} · {health.predictor.using} · {health.predictions} prediction
      {health.predictions === 1 ? "" : "s"}
    </span>
  );
}

export default function Layout({ children }: { children: ReactNode }) {
  const { data: health } = useHealth();

  return (
    <div className="min-h-screen">
      <header className="border-b border-white/10 bg-ink-800/80 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-4 px-6 py-4">
          <div className="mr-auto">
            <p className="text-xs uppercase tracking-[0.2em] text-scan-400">CNN · MRI</p>
            <h1 className="text-xl">Brain Tumour Identification</h1>
          </div>
          <BackendStatus health={health} />
        </div>
        <nav className="mx-auto flex max-w-7xl gap-1 overflow-x-auto px-6 pb-3">
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) =>
                `rounded-lg px-3 py-1.5 text-sm whitespace-nowrap transition ${
                  isActive ? "bg-scan-600/30 text-white" : "text-slate-400 hover:bg-white/5 hover:text-slate-100"
                }`
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
      </header>

      {health?.frontend_built === false && (
        <p className="mx-auto mt-4 max-w-7xl px-6 text-xs text-slate-400">
          This page is served by the Vite dev server and proxies <code className="text-scan-400">/api</code> to FastAPI.
          Run <code className="text-scan-400">npm run build</code> in <code className="text-scan-400">frontend/</code>{" "}
          to let the backend serve the bundle itself.
        </p>
      )}

      <main className="mx-auto max-w-7xl px-6 py-6">{children}</main>

      {health && (
        <footer className="mx-auto max-w-7xl px-6 pb-8 pt-2 text-xs leading-relaxed text-slate-500">
          {health.predictor.disclaimer}
        </footer>
      )}
    </div>
  );
}
