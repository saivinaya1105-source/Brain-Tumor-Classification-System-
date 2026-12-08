import { useMemo } from "react";
import { api } from "../api/client";
import type { BenchmarkPayload, HealthResponse } from "../api/types";
import { Panel, Stat } from "../components/ui";
import { formatPercent, useApi } from "../hooks/useApi";

const PIPELINE = [
  {
    step: "1 · Acquisition",
    body: "T1-weighted brain MRI slices from the open Figshare collection - 3,064 slices from 233 patients split into glioma (1,426), pituitary (930) and meningioma (708) as tabulated in the report.",
  },
  {
    step: "2 · Pre-processing",
    body: "Skull stripping and noise removal, resizing to the network input (128×128×1 for Model 1, 227×227×1 for Model 2) and intensity normalisation.",
  },
  {
    step: "3 · Augmentation",
    body: "Two expanded sets: 12,256 images from four flip/mirror variants, and 15,320 images adding a 45° rotation and salt noise.",
  },
  {
    step: "4 · Convolution stack",
    body: "Repeated conv → ReLU → max-pool blocks with dropout between blocks, learned filters replacing hand-designed texture features.",
  },
  {
    step: "5 · Classification head",
    body: "Flattened feature maps pass through fully connected layers with dropout and end in a three-way softmax over glioma, meningioma and pituitary.",
  },
  {
    step: "6 · Evaluation",
    body: "Accuracy, precision, sensitivity and specificity on 70-15-15 and 60-20-20 partitions, with Adam and SGDM compared at 5/30/50 epochs.",
  },
];

export default function ProjectPage() {
  const health = useApi<HealthResponse>(() => api.health(), []);
  const benchmark = useApi<BenchmarkPayload>(() => api.benchmark(), []);
  const predictor = health.data?.predictor;

  const topRuns = useMemo(
    () => [...(benchmark.data?.accuracy_runs ?? [])].sort((a, b) => b.testing - a.testing).slice(0, 4),
    [benchmark.data],
  );
  const best = topRuns[0];

  return (
    <div className="space-y-5">
      <Panel title="Convolution Neural Network based MRI Brain Tumour Identification">
        <p className="text-sm leading-relaxed text-slate-300">
          Bachelor of Technology project report in Information Technology by Thimmannagari Sai Vishwas (20211A12B1),
          under the guidance of Sandeep Lonkala, M.Tech, Assistant Professor, Department of Information Technology,
          B. V. Raju Institute of Technology (UGC-Autonomous), affiliated to JNTUH. 2020-24.
        </p>
        <p className="mt-3 text-sm leading-relaxed text-slate-400">
          The report compares two custom convolution networks for three-class tumour classification on T1-weighted MRI.
          The deeper 25-layer network trained with Adam on the 15,320-image augmented set reached the published best of
          87.7% validation accuracy and 84.3% testing accuracy over 30 epochs, outperforming both the 16-layer network
          and every SGDM configuration in the same tables.
        </p>
      </Panel>

      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
        <Stat
          label="Best validation"
          value={best ? formatPercent(best.validation) : "-"}
          hint={best ? `Model ${best.model} · ${best.optimizer} · ${best.images} images · ${best.epochs} epochs` : ""}
        />
        <Stat label="Best testing" value={best ? formatPercent(best.testing) : "-"} hint="same configuration" />
        <Stat label="Networks" value="16 / 25 layers" hint="128×128×1 and 227×227×1 inputs" />
        <Stat label="Classes" value="3" hint={health.data?.classes.join(", ") ?? "glioma, meningioma, pituitary"} />
      </div>

      <Panel title="Pipeline as implemented here" hint="Each stage of the report mapped onto this application.">
        <ol className="space-y-3">
          {PIPELINE.map((row) => (
            <li key={row.step} className="rounded-lg border border-white/10 bg-white/5 px-4 py-3">
              <p className="text-xs font-semibold uppercase tracking-wide text-scan-400">{row.step}</p>
              <p className="mt-1 text-sm text-slate-300">{row.body}</p>
            </li>
          ))}
        </ol>
      </Panel>

      <div className="grid gap-5 lg:grid-cols-2">
        <Panel title="Running the real CNN">
          <ol className="list-decimal space-y-2 pl-5 text-sm text-slate-300">
            <li>
              Obtain the Figshare T1-weighted dataset described in section 5.1.1 of the report and lay it out as{" "}
              <code className="text-scan-400">dataset/glioma</code>, <code>meningioma</code>,{" "}
              <code>pituitary</code>, <code>no_tumor</code>.
            </li>
            <li>
              Train the configuration that produced the published best result:{" "}
              <code className="text-scan-400">
                python backend/train/train.py --arch cnn25 --optimizer adam --augment set2 --partition 70-15-15 --epochs
                30 --batch-size 64 --lr 1e-4
              </code>
            </li>
            <li>The checkpoint and its JSON sidecar land in <code className="text-scan-400">backend/checkpoints/</code>.</li>
            <li>
              Restart the API. <code className="text-scan-400">/api/models</code> lists the checkpoint, the Predict page
              selects it, Grad-CAM replaces the demo saliency map, and the confusion matrix on the comparison dashboard
              fills in from the sidecar.
            </li>
          </ol>
          <p className="mt-3 text-xs text-slate-500">
            Current mode: <span className="text-slate-300">{predictor?.using ?? "unknown"}</span> · PyTorch installed:{" "}
            {health.data ? (predictor?.torch_installed ? "yes" : "no") : "…"} · checkpoints{" "}
            {predictor ? predictor.checkpoints.length : "…"} · requested mode {predictor?.requested_mode ?? "…"}.
          </p>
        </Panel>

        <Panel title="What this web app adds">
          <ul className="space-y-2 text-sm text-slate-300">
            <li>FastAPI service with a pluggable predictor interface, SQLite history, and stored scan/heat-map pairs.</li>
            <li>React + Vite front end: upload or pick a slice, read the softmax, dial the attribution overlay.</li>
            <li>Prediction history with review states and PDF or JSON export of each report.</li>
            <li>Model comparison dashboard reproducing Tables I, II, III and IV of the report verbatim.</li>
            <li>Synthetic sample slices so the whole flow works before any patient data is available.</li>
          </ul>
          <p className="mt-3 text-xs leading-relaxed text-slate-500">
            {health.data?.predictor.disclaimer ?? ""}
          </p>
        </Panel>
      </div>

      <Panel title="Accuracy reported" hint="Published figures only - this application reproduces the study, it does not re-validate it.">
        <table className="data">
          <thead>
            <tr>
              <th>Configuration</th>
              <th className="text-right">Validation</th>
              <th className="text-right">Testing</th>
            </tr>
          </thead>
          <tbody>
            {topRuns.map((run) => (
              <tr key={`${run.dataset}-${run.partition}-${run.model}-${run.optimizer}-${run.epochs}`}>
                <td>
                  Model {run.model} · {run.images} images · {run.optimizer} · {run.epochs} epochs · {run.partition}
                </td>
                <td className="text-right tabular-nums">{formatPercent(run.validation)}</td>
                <td className="text-right tabular-nums">{formatPercent(run.testing)}</td>
              </tr>
            ))}
            <tr>
              <td>Sultan, Salem &amp; Al-Atabany (2019), cited as the strongest published baseline</td>
              <td className="text-right text-slate-500">n/a</td>
              <td className="text-right tabular-nums">96.1%</td>
            </tr>
          </tbody>
        </table>
        <p className="mt-3 text-xs text-slate-500">
          The four rows above are the best testing accuracies of Tables II and III; use the comparison dashboard for all
          sixteen runs.
        </p>
      </Panel>
    </div>
  );
}
