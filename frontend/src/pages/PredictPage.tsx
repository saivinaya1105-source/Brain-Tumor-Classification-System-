import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { api, fileFromSample } from "../api/client";
import type { ModelsCatalog, PredictionResponse, SampleScan } from "../api/types";
import ProbabilityBars from "../components/ProbabilityBars";
import ScanViewer from "../components/ScanViewer";
import { DemoBanner, Panel, Stat, classColor } from "../components/ui";
import { useApi, formatDateTime } from "../hooks/useApi";

const EMPTY_HINT =
  "Drop a T1-weighted MRI slice here, or pick one of the built-in synthetic slices below.";

function VerdictCard({ result }: { result: PredictionResponse }) {
  const detected = result.probabilities[result.predicted_class] > 0 && Number(result.features.detected ?? 1) > 0;
  return (
    <div
      className="rounded-xl border p-4"
      style={{
        borderColor: `${classColor(result.predicted_class)}66`,
        background: `${classColor(result.predicted_class)}14`,
      }}
    >
      <p className="text-xs uppercase tracking-[0.2em] text-slate-400">Classification</p>
      <p className="mt-1 text-3xl font-semibold" style={{ color: classColor(result.predicted_class) }}>
        {result.ranked_probabilities[0]?.label ?? result.predicted_class}
      </p>
      <p className="mt-1 text-sm text-slate-300">
        {detected
          ? `Highest posterior class at ${(result.probabilities[result.predicted_class] * 100).toFixed(1)}% of the decision mass.`
          : "Nothing crossed the detection threshold, so the score stays close to the class prior."}
      </p>
      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="Confidence" value={`${(result.confidence * 100).toFixed(1)}%`} />
        <Stat label="Latency" value={`${result.latency_ms.toFixed(1)} ms`} />
        <Stat label="Input" value={`${result.input_size}×${result.input_size}`} hint={`${result.width}×${result.height} source`} />
        <Stat label="Backend" value={result.predictor_backend} hint={result.model_id} />
      </div>
    </div>
  );
}

function Cues({ result }: { result: PredictionResponse }) {
  return (
    <div className="space-y-3">
      <ul className="space-y-2 text-sm text-slate-300">
        {result.cues.map((cue, i) => (
          <li key={i} className="flex gap-2">
            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-scan-400" />
            <span>{cue}</span>
          </li>
        ))}
      </ul>
      {result.notes.length > 0 && (
        <ul className="space-y-1 border-t border-white/10 pt-3 text-xs text-slate-500">
          {result.notes.map((note, i) => (
            <li key={i}>· {note}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default function PredictPage() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [modelId, setModelId] = useState<string>("");
  const [patientRef, setPatientRef] = useState("");
  const [note, setNote] = useState("");
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const inputRef = useRef<HTMLInputElement>(null);
  const models = useApi<ModelsCatalog>(() => api.models(), []);
  const samples = useApi<SampleScan[]>(() => api.samples(), []);

  const served = models.data?.served_models ?? [];
  const selected = useMemo(
    () => served.find((entry) => entry.id === modelId) ?? served.find((entry) => entry.kind === "checkpoint") ?? served[0],
    [served, modelId],
  );

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function choose(next: File | null) {
    setError(null);
    setFile(next);
    if (next && !/\.(png|jpe?g|bmp|tiff?|webp)$/i.test(next.name)) {
      setError(`${next.name} does not look like an image file.`);
    }
  }

  async function useSample(sample: SampleScan) {
    setBusy(true);
    setError(null);
    try {
      choose(await fileFromSample(sample.url));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load the sample.");
    } finally {
      setBusy(false);
    }
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!file || !selected) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await api.predict({ file, modelId: selected.id, patientRef, note }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "The prediction failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-5 lg:grid-cols-[minmax(0,380px)_minmax(0,1fr)]">
      <div className="space-y-5">
        <Panel title="Upload a slice" hint={EMPTY_HINT}>
          <form onSubmit={submit} className="space-y-4">
            <div
              onDragOver={(event) => {
                event.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(event) => {
                event.preventDefault();
                setDragging(false);
                choose(event.dataTransfer.files?.[0] ?? null);
              }}
              className={`rounded-lg border border-dashed px-4 py-6 text-center transition ${
                dragging ? "border-scan-400 bg-scan-600/10" : "border-white/15 bg-black/20"
              }`}
            >
              {preview ? (
                <img src={preview} alt="Selected slice" className="mx-auto max-h-40 rounded object-contain" />
              ) : (
                <p className="py-6 text-sm text-slate-500">No file selected yet</p>
              )}
              <div className="mt-3 flex items-center justify-center gap-2">
                <button type="button" className="btn-ghost" onClick={() => inputRef.current?.click()}>
                  Choose file
                </button>
                {file && (
                  <button type="button" className="btn-ghost" onClick={() => choose(null)}>
                    Clear
                  </button>
                )}
              </div>
              <p className="mt-2 truncate text-xs text-slate-500">{file?.name ?? "PNG / JPEG up to 12 MB"}</p>
              <input
                ref={inputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(event) => choose(event.target.files?.[0] ?? null)}
              />
            </div>

            <div>
              <label className="label" htmlFor="model">
                Predictor
              </label>
              <select
                id="model"
                className="field"
                value={selected?.id ?? ""}
                onChange={(event) => setModelId(event.target.value)}
                disabled={models.loading}
              >
                {served.map((entry) => (
                  <option key={entry.id} value={entry.id}>
                    {entry.label}
                  </option>
                ))}
              </select>
              {selected?.kind === "checkpoint" && selected.metrics.testing_accuracy !== undefined && (
                <p className="mt-1 text-xs text-slate-400">
                  Checkpoint test accuracy {selected.metrics.testing_accuracy.toFixed(1)}% · {selected.layers} layers ·{" "}
                  {selected.input_size}
                </p>
              )}
              {selected?.warning && <p className="mt-1 text-xs text-amber-300">{selected.warning}</p>}
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="label" htmlFor="patient">
                  Patient reference
                </label>
                <input
                  id="patient"
                  className="field"
                  placeholder="optional"
                  value={patientRef}
                  onChange={(event) => setPatientRef(event.target.value)}
                />
              </div>
              <div>
                <label className="label" htmlFor="note">
                  Note
                </label>
                <input
                  id="note"
                  className="field"
                  placeholder="optional"
                  value={note}
                  onChange={(event) => setNote(event.target.value)}
                />
              </div>
            </div>

            <button className="btn w-full" type="submit" disabled={!file || busy}>
              {busy ? "Running…" : "Classify slice"}
            </button>
            {error && <p className="text-sm text-rose-300">{error}</p>}
          </form>
        </Panel>

        <Panel title="Built-in slices" hint="Synthetic stand-ins so the app can be used with no patient data.">
          {samples.loading ? (
            <p className="text-sm text-slate-400">Loading…</p>
          ) : (
            <ul className="grid grid-cols-2 gap-2">
              {(samples.data ?? []).map((sample) => (
                <li key={sample.url}>
                  <button
                    type="button"
                    className="w-full rounded-lg border border-white/10 bg-white/5 p-1.5 text-left transition hover:border-scan-500"
                    onClick={() => useSample(sample)}
                  >
                    <img src={sample.url} alt={sample.name} className="h-16 w-full rounded object-cover" />
                    <span className="mt-1 block truncate text-[11px] text-slate-400">{sample.name}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </Panel>
      </div>

      <div className="space-y-5">
        {result ? (
          <>
            <DemoBanner
              mode={result.demo_mode}
              text="these numbers come from the deterministic stand-in predictor, not from the 16-/25-layer networks of the report. Train a checkpoint with backend/train/train.py and drop it into backend/checkpoints/ to switch to real inference."
            />
            <VerdictCard result={result} />

            <div className="grid gap-5 xl:grid-cols-2">
              <Panel
                title="Slice and attribution"
                hint={`${result.filename} · ${formatDateTime(result.created_at)}`}
                actions={
                  <div className="flex gap-2">
                    <a className="btn-ghost" href={api.reportPdfUrl(result.id)}>
                      PDF report
                    </a>
                    <a className="btn-ghost" href={api.reportJsonUrl(result.id)}>
                      JSON
                    </a>
                  </div>
                }
              >
                <ScanViewer
                  views={{ image_url: result.image_url, heatmap_url: result.heatmap_url }}
                  method={result.heatmap_method}
                />
              </Panel>

              <div className="space-y-5">
                <Panel title="Class probabilities" hint="Softmax output over the three tumour classes.">
                  <ProbabilityBars ranked={result.ranked_probabilities} />
                </Panel>
                <Panel title="Why this call" hint="Every cue below is computed from the image on this request.">
                  <Cues result={result} />
                </Panel>
              </div>
            </div>

            <Panel title="Measurements" hint="Region statistics fed into the decision.">
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
                {Object.entries(result.features).map(([key, value]) => (
                  <div key={key} className="rounded-lg border border-white/10 bg-white/5 px-3 py-2">
                    <p className="text-[11px] uppercase tracking-wide text-slate-400">{key.replace(/_/g, " ")}</p>
                    <p className="tabular-nums text-sm font-medium">{value.toFixed(4)}</p>
                  </div>
                ))}
              </div>
              <p className="mt-3 text-xs text-slate-500">
                Recorded as prediction <code className="text-scan-400">{result.id}</code>.{" "}
                <Link to="/history" className="underline">
                  Open history
                </Link>
              </p>
            </Panel>
          </>
        ) : (
          <Panel title="Result" hint="Nothing classified yet.">
            <div className="flex h-72 flex-col items-center justify-center gap-3 text-center">
              <p className="max-w-sm text-sm text-slate-400">{EMPTY_HINT}</p>
              <p className="text-xs text-slate-500">
                Upload a slice or pick a built-in one, then press <span className="text-slate-300">Classify slice</span>.
              </p>
            </div>
          </Panel>
        )}
      </div>
    </div>
  );
}
