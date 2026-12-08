import type {
  BenchmarkPayload,
  HealthResponse,
  ModelsCatalog,
  PredictionDetail,
  PredictionList,
  PredictionResponse,
  SampleScan,
  StatsResponse,
} from "./types";

const BASE = import.meta.env.VITE_API_BASE ?? "";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, init);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((item: { msg?: string }) => item.msg ?? "").join(", ");
    } catch {
      /* the response was not JSON; keep the status line */
    }
    throw new ApiError(detail, response.status);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/api/health"),
  models: () => request<ModelsCatalog>("/api/models"),
  benchmark: () => request<BenchmarkPayload>("/api/benchmark"),
  samples: () => request<SampleScan[]>("/api/samples"),

  predict: (input: { file: File; modelId?: string; patientRef?: string; note?: string }) => {
    const form = new FormData();
    form.append("file", input.file);
    if (input.modelId) form.append("model_id", input.modelId);
    if (input.patientRef) form.append("patient_ref", input.patientRef);
    if (input.note) form.append("note", input.note);
    return request<PredictionResponse>("/api/predict", { method: "POST", body: form });
  },

  predictions: (params: { limit?: number; offset?: number; predictedClass?: string; search?: string }) => {
    const query = new URLSearchParams();
    if (params.limit) query.set("limit", String(params.limit));
    if (params.offset) query.set("offset", String(params.offset));
    if (params.predictedClass) query.set("predicted_class", params.predictedClass);
    if (params.search) query.set("search", params.search);
    const suffix = query.toString() ? `?${query.toString()}` : "";
    return request<PredictionList>(`/api/predictions${suffix}`);
  },

  prediction: (id: string) => request<PredictionDetail>(`/api/predictions/${id}`),
  stats: () => request<StatsResponse>("/api/stats"),

  setReview: (id: string, status: string) =>
    request<PredictionList["items"][number]>(`/api/predictions/${id}/review?status=${encodeURIComponent(status)}`, {
      method: "POST",
    }),

  remove: (id: string) => request<{ deleted: string }>(`/api/predictions/${id}`, { method: "DELETE" }),

  reportJsonUrl: (id: string) => `${BASE}/api/predictions/${id}/report.json`,
  reportPdfUrl: (id: string) => `${BASE}/api/predictions/${id}/report.pdf`,
};

/** Fetches a sample image from the backend and wraps it as an uploadable File. */
export async function fileFromSample(url: string): Promise<File> {
  const response = await fetch(`${BASE}${url}`);
  if (!response.ok) throw new ApiError(`Could not load ${url}`, response.status);
  const blob = await response.blob();
  const name = url.split("/").pop() ?? "sample.png";
  return new File([blob], name, { type: blob.type || "image/png" });
}
