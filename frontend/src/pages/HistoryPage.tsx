import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { ClassName, PredictionDetail, PredictionList, StatsResponse } from "../api/types";
import ProbabilityBars from "../components/ProbabilityBars";
import ScanViewer from "../components/ScanViewer";
import { Panel, ReviewPill, Stat, classColor } from "../components/ui";
import { formatDateTime, formatPercent, useApi } from "../hooks/useApi";

const PAGE_SIZE = 12;
const CLASS_OPTIONS: ClassName[] = ["glioma", "meningioma", "pituitary", "no_tumor"];

function StatsHeader({ stats }: { stats: StatsResponse | null }) {
  if (!stats) return null;
  const classes = Object.entries(stats.by_class).sort((a, b) => b[1] - a[1]);
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
      <Stat label="Predictions" value={stats.total} />
      <Stat
        label="Mean confidence"
        value={stats.mean_confidence === null ? "-" : formatPercent(stats.mean_confidence * 100)}
      />
      <Stat
        label="Mean latency"
        value={stats.mean_latency_ms === null ? "-" : `${stats.mean_latency_ms.toFixed(1)} ms`}
      />
      <Stat
        label="Backends"
        value={Object.keys(stats.by_backend).length}
        hint={Object.entries(stats.by_backend)
          .map(([name, n]) => `${name} ${n}`)
          .join(" · ")}
      />
      {classes.length > 0 && (
        <div className="col-span-2 flex flex-wrap items-center gap-2 sm:col-span-4">
          {classes.map(([name, count]) => (
            <span key={name} className="chip">
              <span className="h-2 w-2 rounded-sm" style={{ background: classColor(name) }} />
              {name} · {count}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

function Detail({
  id,
  onChanged,
  onClose,
}: {
  id: string;
  onChanged: () => void;
  onClose: () => void;
}) {
  const detail = useApi<PredictionDetail>(() => api.prediction(id), [id]);
  const [busy, setBusy] = useState(false);
  const row = detail.data;

  async function review(status: string) {
    if (!row) return;
    setBusy(true);
    try {
      await api.setReview(row.id, status);
      detail.reload();
      onChanged();
    } finally {
      setBusy(false);
    }
  }

  async function remove() {
    if (!row) return;
    setBusy(true);
    try {
      await api.remove(row.id);
      onChanged();
      onClose();
    } finally {
      setBusy(false);
    }
  }

  if (detail.loading)
    return (
      <Panel title="Prediction">
        <p className="text-sm text-slate-400">Loading…</p>
      </Panel>
    );
  if (!row) return <Panel title="Prediction" hint={detail.error ?? "Not found"}><div /></Panel>;

  return (
    <Panel
      title={`${row.class_label} · ${row.filename}`}
      hint={`${formatDateTime(row.created_at)} · ${row.model_id} · ${row.review_status}`}
      actions={
        <div className="flex flex-wrap gap-2">
          <a className="btn-ghost" href={api.reportPdfUrl(row.id)}>
            PDF report
          </a>
          <a className="btn-ghost" href={api.reportJsonUrl(row.id)}>
            JSON
          </a>
          <button type="button" className="btn-ghost" onClick={onClose}>
            Close
          </button>
        </div>
      }
    >
      <div className="grid gap-5 xl:grid-cols-2">
        <ScanViewer
          views={{ image_url: row.image_url, heatmap_url: row.heatmap_url }}
          method={row.heatmap_method}
          height={300}
        />
        <div className="space-y-4">
          <ProbabilityBars ranked={row.ranked_probabilities} />
          <ul className="space-y-2 text-sm text-slate-300">
            {row.cues.map((cue, i) => (
              <li key={i} className="flex gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-scan-400" />
                <span>{cue}</span>
              </li>
            ))}
          </ul>
          {(row.patient_ref || row.note) && (
            <p className="rounded-lg border border-white/10 bg-white/5 px-3 py-2 text-xs text-slate-400">
              {row.patient_ref && <span className="mr-2 text-slate-300">{row.patient_ref}</span>}
              {row.note}
            </p>
          )}
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {Object.entries(row.features).map(([key, value]) => (
              <div key={key} className="rounded-lg border border-white/10 bg-white/5 px-2 py-1.5">
                <p className="text-[10px] uppercase tracking-wide text-slate-400">{key.replace(/_/g, " ")}</p>
                <p className="tabular-nums text-xs">{value.toFixed(3)}</p>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-white/10 pt-4">
        <ReviewPill status={row.review_status} />
        <button type="button" className="btn-ghost" disabled={busy} onClick={() => review("reviewed")}>
          Mark reviewed
        </button>
        <button type="button" className="btn-ghost" disabled={busy} onClick={() => review("escalated")}>
          Escalate
        </button>
        <button type="button" className="btn-ghost" disabled={busy} onClick={() => review("pending")}>
          Reset to pending
        </button>
        <button
          type="button"
          className="btn-ghost ml-auto hover:border-rose-400/60 hover:text-rose-200"
          disabled={busy}
          onClick={remove}
        >
          Delete
        </button>
      </div>
    </Panel>
  );
}

export default function HistoryPage() {
  const [offset, setOffset] = useState(0);
  const [predictedClass, setPredictedClass] = useState("");
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState<string | null>(null);

  const list = useApi<PredictionList>(
    () => api.predictions({ limit: PAGE_SIZE, offset, predictedClass: predictedClass || undefined, search: search || undefined }),
    [offset, predictedClass, search],
  );
  const stats = useApi<StatsResponse>(() => api.stats(), []);

  const items = list.data?.items ?? [];
  const total = list.data?.total ?? 0;

  useEffect(() => setOffset(0), [predictedClass, search]);

  return (
    <div className="space-y-5">
      <Panel title="Session statistics" hint="Everything recorded in the local SQLite database.">
        <StatsHeader stats={stats.data} />
      </Panel>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)]">
        <Panel
          title="Prediction history"
          hint={list.loading ? "loading…" : `${total} record${total === 1 ? "" : "s"}`}
          actions={
            <button type="button" className="btn-ghost" onClick={() => { list.reload(); stats.reload(); }}>
              Refresh
            </button>
          }
        >
          <div className="mb-3 flex gap-2">
            <input
              className="field"
              placeholder="Search file or patient reference"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
            <select className="field w-40" value={predictedClass} onChange={(event) => setPredictedClass(event.target.value)}>
              <option value="">All classes</option>
              {CLASS_OPTIONS.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </div>

          {list.error && <p className="mb-2 text-sm text-rose-300">{list.error}</p>}

          <div className="max-h-[520px] overflow-y-auto">
            <table className="data">
              <thead>
                <tr>
                  <th>Scan</th>
                  <th>Class</th>
                  <th className="text-right">Conf.</th>
                  <th>Review</th>
                </tr>
              </thead>
              <tbody>
                {items.map((row) => (
                  <tr
                    key={row.id}
                    role="button"
                    tabIndex={0}
                    aria-pressed={selected === row.id}
                    onClick={() => setSelected(row.id)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        setSelected(row.id);
                      }
                    }}
                    className={`cursor-pointer transition hover:bg-white/5 focus:bg-white/5 focus:outline-none ${
                      selected === row.id ? "bg-scan-600/15" : ""
                    }`}
                  >
                    <td>
                      <div className="flex items-center gap-2">
                        {row.heatmap_url ? (
                          <img src={row.heatmap_url} alt="" className="h-9 w-9 rounded object-cover" />
                        ) : (
                          <div className="h-9 w-9 rounded bg-white/5" />
                        )}
                        <div className="min-w-0">
                          <p className="truncate text-xs font-medium">{row.filename}</p>
                          <p className="truncate text-[11px] text-slate-500">
                            {formatDateTime(row.created_at)}
                            {row.patient_ref ? ` · ${row.patient_ref}` : ""}
                          </p>
                        </div>
                      </div>
                    </td>
                    <td>
                      <span className="inline-flex items-center gap-1.5 text-xs" style={{ color: classColor(row.predicted_class) }}>
                        <span className="h-2 w-2 rounded-sm" style={{ background: classColor(row.predicted_class) }} />
                        {row.predicted_class}
                        {row.demo_mode && <span className="text-[10px] text-amber-300">demo</span>}
                      </span>
                    </td>
                    <td className="text-right tabular-nums text-xs">{(row.confidence * 100).toFixed(1)}%</td>
                    <td>
                      <ReviewPill status={row.review_status} />
                    </td>
                  </tr>
                ))}
                {!list.loading && items.length === 0 && (
                  <tr>
                    <td colSpan={4} className="py-6 text-center text-sm text-slate-500">
                      No predictions match this filter.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <div className="mt-3 flex items-center justify-between text-xs text-slate-400">
            <button
              type="button"
              className="btn-ghost"
              disabled={offset === 0}
              onClick={() => setOffset((value) => Math.max(0, value - PAGE_SIZE))}
            >
              Previous
            </button>
            <span>
              {total === 0 ? 0 : offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
            </span>
            <button
              type="button"
              className="btn-ghost"
              disabled={offset + PAGE_SIZE >= total}
              onClick={() => setOffset((value) => value + PAGE_SIZE)}
            >
              Next
            </button>
          </div>
        </Panel>

        {selected ? (
          <Detail
            id={selected}
            onChanged={() => {
              list.reload();
              stats.reload();
            }}
            onClose={() => setSelected(null)}
          />
        ) : (
          <Panel title="Detail" hint="Select a row to inspect the full record.">
            <div className="flex h-64 items-center justify-center text-sm text-slate-500">
              Nothing selected
            </div>
          </Panel>
        )}
      </div>
    </div>
  );
}
