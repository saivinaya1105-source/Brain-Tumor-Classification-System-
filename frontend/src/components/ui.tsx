import type { ReactNode } from "react";

export const CLASS_COLORS: Record<string, string> = {
  glioma: "#f97316",
  meningioma: "#2dd4bf",
  pituitary: "#a78bfa",
  no_tumor: "#64748b",
};

export function classColor(name: string): string {
  return CLASS_COLORS[name] ?? "#94a3b8";
}

export function Panel({
  title,
  hint,
  children,
  actions,
}: {
  title?: string;
  hint?: string;
  children: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <section className="panel">
      {(title || actions) && (
        <header className="mb-3 flex flex-wrap items-center gap-3">
          <div className="mr-auto">
            {title && <h2>{title}</h2>}
            {hint && <p className="mt-0.5 text-xs text-slate-400">{hint}</p>}
          </div>
          {actions}
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="rounded-lg border border-white/10 bg-white/5 px-3 py-2">
      <p className="text-[11px] uppercase tracking-wide text-slate-400">{label}</p>
      <p className="text-lg font-semibold leading-tight">{value}</p>
      {hint && <p className="mt-0.5 text-[11px] text-slate-500">{hint}</p>}
    </div>
  );
}

export function DemoBanner({ mode, text }: { mode: boolean; text: string }) {
  if (!mode) return null;
  return (
    <div className="rounded-lg border border-amber-400/40 bg-amber-400/10 px-4 py-3 text-sm text-amber-100">
      <span className="font-semibold">Demo predictor.</span> {text}
    </div>
  );
}

export function ReviewPill({ status }: { status: string }) {
  const styles: Record<string, string> = {
    pending: "border-white/10 bg-white/5 text-slate-300",
    reviewed: "border-emerald-400/40 bg-emerald-400/10 text-emerald-200",
    escalated: "border-rose-400/40 bg-rose-400/10 text-rose-200",
  };
  return (
    <span className={`rounded-full border px-2 py-0.5 text-[11px] capitalize ${styles[status] ?? styles.pending}`}>
      {status}
    </span>
  );
}
