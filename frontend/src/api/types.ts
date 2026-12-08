export type ClassName = "glioma" | "meningioma" | "pituitary" | "no_tumor" | string;

export interface ClassProbability {
  name: ClassName;
  label: string;
  probability: number;
}

export interface PredictionResponse {
  id: string;
  created_at: string;
  filename: string;
  model_id: string;
  predictor_backend: string;
  demo_mode: boolean;
  predicted_class: ClassName;
  confidence: number;
  probabilities: Record<string, number>;
  ranked_probabilities: ClassProbability[];
  heatmap_method: string;
  heatmap_available: boolean;
  input_size: number;
  width: number;
  height: number;
  latency_ms: number;
  features: Record<string, number>;
  cues: string[];
  notes: string[];
  disclaimer: string;
  image_url: string;
  heatmap_url: string;
  scan_preview: string;
  heatmap_preview: string;
  patient_ref: string | null;
  note: string | null;
}

export interface PredictionSummary {
  id: string;
  created_at: string;
  filename: string;
  predicted_class: ClassName;
  confidence: number;
  model_id: string;
  predictor_backend: string;
  demo_mode: boolean;
  heatmap_url: string | null;
  image_url: string;
  patient_ref: string | null;
  review_status: string;
}

export interface PredictionList {
  items: PredictionSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface PredictionDetail extends PredictionSummary {
  probabilities: Record<string, number>;
  ranked_probabilities: ClassProbability[];
  heatmap_method: string;
  features: Record<string, number>;
  cues: string[];
  notes?: string[];
  input_size: number;
  width: number;
  height: number;
  latency_ms: number;
  patient_ref: string | null;
  note: string | null;
  report_url: string;
  class_label: string;
}

export interface StatsResponse {
  total: number;
  mean_confidence: number | null;
  mean_latency_ms: number | null;
  by_class: Record<string, number>;
  by_backend: Record<string, number>;
  daily: { day: string; n: number }[];
}

export interface ServedModel {
  id: string;
  label: string;
  kind: "checkpoint" | "demo";
  available: boolean;
  layers: number | null;
  input_size: string | number;
  classes: string[];
  metrics: {
    validation_accuracy?: number;
    testing_accuracy?: number;
    testing?: {
      confusion_matrix?: number[][];
      confusion_layout?: { rows?: string; columns?: string; order?: string[] };
      per_class?: Record<string, { accuracy: number }>;
    };
  };
  warning?: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  predictor: {
    requested_mode: string;
    torch_installed: boolean;
    checkpoints: { model_id: string; arch?: string; metrics?: Record<string, unknown> }[];
    using: string;
    demo_mode: boolean;
    disclaimer: string;
  };
  classes: string[];
  max_upload_bytes: number;
  database: string;
  predictions: number;
  frontend_built: boolean;
}

export interface ModelsCatalog {
  backend: HealthResponse["predictor"];
  served_models: ServedModel[];
  report_models: {
    id: string;
    label: string;
    layers: number;
    input: string;
    batch_size: number;
    learning_rate: number;
    summary: string;
    best_testing_accuracy: number;
    best_validation_accuracy: number;
  }[];
  dataset: BenchmarkDataset;
  optimizers: { id: string; label: string; note: string }[];
}

export interface BenchmarkDataset {
  source: string;
  report_reference: string;
  original_images: number;
  patients: number;
  classes: { name: string; patients: number; slices: number; origin: string }[];
  augmented_sets: { id: string; images: number; factor: number; transforms: string[] }[];
  partitions: string[];
}

export interface AccuracyRun {
  dataset: string;
  images: number;
  partition: string;
  model: number;
  optimizer: string;
  epochs: number;
  validation: number;
  testing: number;
}

export interface BenchmarkPayload {
  class_order: string[];
  dataset: BenchmarkDataset;
  models: ModelsCatalog["report_models"];
  optimizers: { id: string; label: string; note: string }[];
  accuracy_runs: AccuracyRun[];
  per_class_accuracy: Record<string, Record<string, Record<string, number>>>;
  model1_class_accuracy: Record<string, number>;
  metric_definitions: { name: string; formula: string; source: string }[];
  literature: { authors: string; method: string; accuracy: number | null; note: string }[];
  conclusion_points: string[];
  note: string;
}

export interface SampleScan {
  name: string;
  url: string;
  hint: string;
}
