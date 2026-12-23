import type { AttackResult, BatchReport, CapacityReport, Job, Leakage, Coding, Predictor, Rect, Recovery, RobustnessReport, RuntimeReport, Share, WorkedExamples } from "./types";

const API = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

async function json<T>(response: Response): Promise<T> {
  const body = await response.json();
  if (!response.ok) throw new Error(body.detail ?? "Request failed");
  return body as T;
}

export async function encodeOwner(file: File, seed: number, predictor: Predictor, rect: Rect, msaMode: Job["msaMode"], inpainting: "telea" | "contextual" | "lama" = "telea", r = 3, n = 4, coding: Coding = "areas"): Promise<Job> {
  const form = new FormData();
  form.append("file", file);
  form.append("seed", String(seed));
  form.append("predictor", predictor);
  form.append("top", String(rect.top));
  form.append("left", String(rect.left));
  form.append("height", String(rect.height));
  form.append("width", String(rect.width));
  form.append("msa_mode", msaMode);
  form.append("inpainting", inpainting);
  form.append("coding", coding);
  form.append("r", String(r));
  form.append("n", String(n));
  return json<Job>(await fetch(`${API}/api/owner/encode`, { method: "POST", body: form }));
}

export type MsaPreview = Rect & { saliency: string | null };

export async function previewMsa(file: File, msaMode: Job["msaMode"], rect: Rect): Promise<MsaPreview> {
  const form = new FormData();
  form.append("file", file);
  form.append("msa_mode", msaMode);
  form.append("height", String(rect.height));
  form.append("width", String(rect.width));
  return json<MsaPreview>(await fetch(`${API}/api/owner/preview-msa`, { method: "POST", body: form }));
}

export async function recover(jobId: string, stage: number, shareIndexes: number[]): Promise<Recovery> {
  return json<Recovery>(await fetch(`${API}/api/receiver/recover`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, stage, shareIndexes }),
  }));
}

export async function recoverAutomatically(jobId: string, stage: number): Promise<Recovery> {
  return json<Recovery>(await fetch(`${API}/api/receiver/recover-auto`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, stage, shareIndexes: [] }),
  }));
}

export async function embedPayload(jobId: string, shareIndex: number, payload: string): Promise<{ message: string; share: Share; crc: string }> {
  return json(await fetch(`${API}/api/data-hider/embed`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, shareIndex, payload }),
  }));
}

export async function extractPayload(jobId: string, shareIndex: number): Promise<{ payload: string; crc: string }> {
  return json(await fetch(`${API}/api/data-hider/extract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, shareIndex }),
  }));
}

export async function simulateAttack(jobId: string, attack: string): Promise<AttackResult> {
  return json<AttackResult>(await fetch(`${API}/api/receiver/attack`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, attack }),
  }));
}

export async function analyseLeakage(jobId: string, shareIndexes: number[]): Promise<Leakage> {
  return json<Leakage>(await fetch(`${API}/api/analysis/leakage`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, shareIndexes }),
  }));
}

export async function measureRuntime(jobId: string, runs = 3): Promise<RuntimeReport> {
  return json<RuntimeReport>(await fetch(`${API}/api/analysis/runtime`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, runs }),
  }));
}

export async function measureCapacity(jobId: string): Promise<CapacityReport> {
  return json<CapacityReport>(await fetch(`${API}/api/analysis/capacity`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId }),
  }));
}

export async function measureRobustness(jobId: string): Promise<RobustnessReport> {
  return json<RobustnessReport>(await fetch(`${API}/api/analysis/robustness`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, trials: 1024 }),
  }));
}

export async function runBatch(predictor: Predictor): Promise<BatchReport> {
  return json<BatchReport>(await fetch(`${API}/api/analysis/batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ predictor }),
  }));
}

export async function fetchWorkedExamples(): Promise<WorkedExamples> {
  return json<WorkedExamples>(await fetch(`${API}/api/analysis/worked-examples`));
}
