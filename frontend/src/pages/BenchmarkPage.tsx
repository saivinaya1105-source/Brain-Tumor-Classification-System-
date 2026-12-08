import { useMemo, useState } from "react";
import { api } from "../api/client";
import type { AccuracyRun, BenchmarkPayload, ModelsCatalog } from "../api/types";
import ConfusionMatrix from "../components/ConfusionMatrix";
import { Panel, Stat, classColor } from "../components/ui";
import { formatPercent, useApi } from "../hooks/useApi";

const CLASS_ORDER_FALLBACK = ["glioma", "meningioma", "pituitary"];

function runKey(run: AccuracyRun): string {
  return `${run.dataset} · ${run.partition} · ${run.optimizer} · model ${run.model} · ${run.epochs} epochs`;
}

/** Horizontal bars so the 16 published runs can be compared at a glance. */
function RunChart({ runs }: { runs: AccuracyRun[] }) {
  const ordered = [...runs].sort((a, b) => b.testing - a.testing);
  return (
    <ul className="space-y-3">
      {ordered.map((run) => (
        <li key={runKey(run)}>
          <div className="mb-1 flex items-baseline justify-between gap-3 text-xs">
            <span className="truncate text-slate-300">{runKey(run)}</span>
            <span className="shrink-0 tabular-nums text-slate-400">
              val {run.validation.toFixed(1)} · test {run.testing.toFixed(1)}
            </span>
          </div>
          <div className="space-y-1">
            <div className="h-2 overflow-hidden rounded-full bg-white/5">
              <div className="h-full rounded-full bg-white/25" style={{ width: `${run.validation}%` }} />
            </div>
            <div className="h-2.5 overflow-hidden rounded-full bg-white/5">
              <div className="h-full rounded-full bg-scan-500" style={{ width: `${run.testing}%` }} />
            </div>
          </div>
        </li>
      ))}
    </ul>
  );
}

function PerClass({ benchmark }: { benchmark: BenchmarkPayload }) {
  const [setId, setSetId] = useState("set2");
  const [split, setSplit] = useState<"validation" | "testing">("testing");
  const byClass = benchmark.per_class_accuracy[setId]?.[split] ?? {};
  const order = benchmark.class_order.length ? benchmark.class_order : CLASS_ORDER_FALLBACK;
  const max = Math.max(...Object.values(byClass), 1);

  return (
    <div>
      <div className="mb-3 flex gap-2">
        <select className="field w-40" value={setId} onChange={(event) => setSetId(event.target.value)}>
          {Object.keys(benchmark.per_class_accuracy).map((key) => (
            <option key={key} value={key}>
              {key}
            </option>
          ))}
        </select>
        <select className="field w-40" value={split} onChange={(event) => setSplit(event.target.value as typeof split)}>
          <option value="validation">validation</option>
          <option value="testing">testing</option>
        </select>
      </div>
      <ul className="space-y-2.5">
        {order.map((name) => (
          <li key={name}>
            <div className="mb-1 flex justify-between text-sm">
              <span className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-sm" style={{ background: classColor(name) }} />
                {name}
              </span>
              <span className="tabular-nums text-slate-300">{formatPercent(byClass[name])}</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-white/5">
              <div
                className="h-full rounded-full"
                style={{ width: `${((byClass[name] ?? 0) / max) * 100}%`, background: classColor(name) }}
              />
            </div>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-xs text-slate-500">
        The report publishes its confusion matrices as figures only, so per-class accuracies are charted here instead of
        invented cell counts. Trained checkpoints on this machine show their real matrices below.
      </p>
    </div>
  );
}

export default function BenchmarkPage() {
  const benchmark = useApi<BenchmarkPayload>(() => api.benchmark(), []);
  const models = useApi<ModelsCatalog>(() => api.models(), []);
  const [optimizer, setOptimizer] = useState("");
  const [setId, setSetId] = useState("");

  const runs = benchmark.data?.accuracy_runs ?? [];
  const filtered = useMemo(
    () =>
      runs.filter(
        (run) => (!optimizer || run.optimizer === optimizer) && (!setId || run.dataset === setId),
      ),
    [runs, optimizer, setId],
  );

  const best = useMemo(() => [...runs].sort((a, b) => b.testing - a.testing)[0], [runs]);
  const checkpoints = (models.data?.served_models ?? []).filter((entry) => entry.kind === "checkpoint");

  if (benchmark.loading) return <Panel title="Model comparison"><p className="text-sm text-slate-400">Loading…</p></Panel>;
  if (!benchmark.data) return <Panel title="Model comparison" hint={benchmark.error ?? "No data"}><div /></Panel>;

  const payload = benchmark.data;

  return (
    <div className="space-y-5">
      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
        <Stat
          label="Best published test accuracy"
          value={best ? formatPercent(best.testing) : "-"}
          hint={best ? runKey(best) : ""}
        />
        <Stat label="Runs reported" value={runs.length} hint="Tables II and III" />
        <Stat label="Slices in dataset" value={payload.dataset.original_images} hint={`${payload.dataset.patients} patients`} />
        <Stat
          label="Checkpoints on this server"
          value={checkpoints.length}
          hint={checkpoints.length ? "confusion matrices below" : "train one with backend/train/train.py"}
        />
      </div>

      <Panel title="Published accuracy" hint="Every configuration measured in the project report."
        actions={
          <div className="flex gap-2">
            <select className="field w-32" value={setId} onChange={(event) => setSetId(event.target.value)}>
              <option value="">all sets</option>
              {payload.dataset.augmented_sets.map((set) => (
                <option key={set.id} value={set.id}>
                  {set.id} · {set.images}
                </option>
              ))}
            </select>
            <select className="field w-32" value={optimizer} onChange={(event) => setOptimizer(event.target.value)}>
              <option value="">all optimizers</option>
              {payload.optimizers.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        }
      >
        <p className="mb-3 flex flex-wrap gap-4 text-xs text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-4 rounded-full bg-white/25" /> validation
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-4 rounded-full bg-scan-500" /> testing
          </span>
        </p>
        <RunChart runs={filtered} />
      </Panel>

      <div className="grid gap-5 xl:grid-cols-2">
        <Panel title="Networks compared" hint="Layer counts and inputs exactly as specified in the report.">
          <table className="data">
            <thead>
              <tr>
                <th>Model</th>
                <th className="text-center">Layers</th>
                <th className="text-center">Input</th>
                <th className="text-center">Batch</th>
                <th className="text-right">Best test</th>
              </tr>
            </thead>
            <tbody>
              {payload.models.map((model) => (
                <tr key={model.id}>
                  <td>
                    <p className="font-medium">{model.label}</p>
                    <p className="text-xs text-slate-500">{model.summary}</p>
                  </td>
                  <td className="text-center">{model.layers}</td>
                  <td className="text-center text-xs">{model.input}</td>
                  <td className="text-center">{model.batch_size}</td>
                  <td className="text-right tabular-nums">{formatPercent(model.best_testing_accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-3 space-y-2">
            {payload.optimizers.map((opt) => (
              <p key={opt.id} className="text-xs text-slate-400">
                <span className="font-medium text-slate-200">{opt.label}</span> — {opt.note}
              </p>
            ))}
          </div>
        </Panel>

        <Panel title="Per-class accuracy" hint="Table IV of the report.">
          <PerClass benchmark={payload} />
        </Panel>
      </div>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <Panel title="Dataset" hint={payload.dataset.report_reference}>
          <p className="mb-3 text-sm text-slate-300">{payload.dataset.source}</p>
          <table className="data">
            <thead>
              <tr>
                <th>Class</th>
                <th className="text-right">Patients</th>
                <th className="text-right">Slices</th>
                <th>Origin</th>
              </tr>
            </thead>
            <tbody>
              {payload.dataset.classes.map((row) => (
                <tr key={row.name}>
                  <td>
                    <span className="inline-flex items-center gap-2">
                      <span className="h-2.5 w-2.5 rounded-sm" style={{ background: classColor(row.name) }} />
                      {row.name}
                    </span>
                  </td>
                  <td className="text-right tabular-nums">{row.patients}</td>
                  <td className="text-right tabular-nums">{row.slices}</td>
                  <td className="text-xs text-slate-400">{row.origin}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-4 space-y-2">
            {payload.dataset.augmented_sets.map((set) => (
              <div key={set.id} className="rounded-lg border border-white/10 bg-white/5 px-3 py-2">
                <p className="text-sm font-medium">
                  {set.id} — {set.images} images ({set.factor}×)
                </p>
                <p className="text-xs text-slate-400">{set.transforms.join(" · ")}</p>
              </div>
            ))}
            <p className="text-xs text-slate-500">Partitions used: {payload.dataset.partitions.join(" and ")}</p>
          </div>
        </Panel>

        <div className="space-y-5">
          <Panel title="Metrics" hint="Definitions the report used for the tables above.">
            <table className="data">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Formula</th>
                  <th>Source</th>
                </tr>
              </thead>
              <tbody>
                {payload.metric_definitions.map((metric) => (
                  <tr key={metric.name}>
                    <td className="font-medium">{metric.name}</td>
                    <td className="text-xs">
                      <code className="text-scan-400">{metric.formula}</code>
                    </td>
                    <td className="text-xs text-slate-400">{metric.source}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>

          <Panel title="Related work cited" hint="Accuracy figures quoted in the report's literature review.">
            <ul className="space-y-2 text-sm">
              {payload.literature.map((entry) => (
                <li key={entry.authors} className="rounded-lg border border-white/10 bg-white/5 px-3 py-2">
                  <div className="flex items-baseline justify-between gap-3">
                    <span className="font-medium">{entry.authors}</span>
                    <span className="tabular-nums text-slate-300">
                      {entry.accuracy === null ? "n/a" : formatPercent(entry.accuracy)}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400">{entry.method}</p>
                  <p className="text-xs text-slate-500">{entry.note}</p>
                </li>
              ))}
            </ul>
          </Panel>
        </div>
      </div>

      <Panel title="Conclusions drawn in the report">
        <ul className="space-y-2 text-sm text-slate-300">
          {payload.conclusion_points.map((point, i) => (
            <li key={i} className="flex gap-2">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-scan-400" />
              <span>{point}</span>
            </li>
          ))}
        </ul>
      </Panel>

      <Panel
        title="Confusion matrices from this server"
        hint="Populated only by checkpoints trained on the real dataset - these are measurements, not report figures."
      >
        {checkpoints.length === 0 ? (
          <p className="text-sm text-slate-400">
            No trained checkpoint is present. Run{" "}
            <code className="text-scan-400">backend/train/train.py</code> and drop the <code>.pt</code> file into{" "}
            <code className="text-scan-400">backend/checkpoints/</code>; the app picks it up automatically.
          </p>
        ) : (
          <div className="grid gap-5 lg:grid-cols-2">
            {checkpoints.map((entry) => {
              const testing = entry.metrics.testing;
              const matrix = testing?.confusion_matrix;
              const order = testing?.confusion_layout?.order ?? CLASS_ORDER_FALLBACK;
              const perClass = testing?.per_class ?? {};
              return (
                <div key={entry.id} className="rounded-lg border border-white/10 bg-white/5 p-4">
                  <p className="mb-1 font-medium">{entry.label}</p>
                  <p className="mb-3 text-xs text-slate-400">
                    {entry.layers} layers · input {entry.input_size} · validation {formatPercent(entry.metrics.validation_accuracy)} ·
                    testing {formatPercent(entry.metrics.testing_accuracy)}
                  </p>
                  {matrix ? (
                    <ConfusionMatrix matrix={matrix} order={order} />
                  ) : (
                    <p className="text-xs text-slate-500">This checkpoint saved no test confusion matrix.</p>
                  )}
                  {Object.keys(perClass).length > 0 && (
                    <p className="mt-2 text-xs text-slate-400">
                      {Object.entries(perClass)
                        .map(([name, metric]) => `${name} ${metric.accuracy.toFixed(1)}%`)
                        .join(" · ")}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </Panel>
    </div>
  );
}
