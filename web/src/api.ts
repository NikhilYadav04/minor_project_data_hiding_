import type { AttackResult, BatchReport, CapacityReport, Job, Leakage, Coding, Predictor, Rect, Recovery, RobustnessReport, RuntimeReport, Share, WorkedExamples } from "./types";

const API = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

export class ServerDown extends Error {}

async function send(url: string, options?: RequestInit): Promise<Response> {
  try {
    return await fetch(url, options);
  } catch {
    throw new ServerDown("The server did not answer. Check that it is running, then try again.");
  }
}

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
  return json<Job>(await send(`${API}/api/owner/encode`, { method: "POST", body: form }));
}

export type MsaPreview = Rect & { saliency: string | null };

export async function previewMsa(file: File, msaMode: Job["msaMode"], rect: Rect): Promise<MsaPreview> {
  const form = new FormData();
  form.append("file", file);
  form.append("msa_mode", msaMode);
  form.append("height", String(rect.height));
  form.append("width", String(rect.width));
  return json<MsaPreview>(await send(`${API}/api/owner/preview-msa`, { method: "POST", body: form }));
}

export async function recover(jobId: string, stage: number, shareIndexes: number[]): Promise<Recovery> {
  return json<Recovery>(await send(`${API}/api/receiver/recover`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, stage, shareIndexes }),
  }));
}

export async function recoverAutomatically(jobId: string, stage: number): Promise<Recovery> {
  return json<Recovery>(await send(`${API}/api/receiver/recover-auto`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, stage, shareIndexes: [] }),
  }));
}

export async function embedPayload(jobId: string, shareIndex: number, payload: string): Promise<{ message: string; share: Share; crc: string }> {
  return json(await send(`${API}/api/data-hider/embed`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, shareIndex, payload }),
  }));
}

export async function extractPayload(jobId: string, shareIndex: number): Promise<{ payload: string; crc: string }> {
  return json(await send(`${API}/api/data-hider/extract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, shareIndex }),
  }));
}

export async function simulateAttack(jobId: string, attack: string): Promise<AttackResult> {
  return json<AttackResult>(await send(`${API}/api/receiver/attack`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, attack }),
  }));
}

export async function analyseLeakage(jobId: string, shareIndexes: number[]): Promise<Leakage> {
  return json<Leakage>(await send(`${API}/api/analysis/leakage`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, shareIndexes }),
  }));
}

export async function measureRuntime(jobId: string, runs = 3): Promise<RuntimeReport> {
  return json<RuntimeReport>(await send(`${API}/api/analysis/runtime`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, runs }),
  }));
}

export async function measureCapacity(jobId: string): Promise<CapacityReport> {
  return json<CapacityReport>(await send(`${API}/api/analysis/capacity`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId }),
  }));
}

export async function measureRobustness(jobId: string): Promise<RobustnessReport> {
  return json<RobustnessReport>(await send(`${API}/api/analysis/robustness`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId, trials: 1024 }),
  }));
}

export async function runBatch(predictor: Predictor): Promise<BatchReport> {
  return json<BatchReport>(await send(`${API}/api/analysis/batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ predictor }),
  }));
}

export async function fetchWorkedExamples(): Promise<WorkedExamples> {
  return json<WorkedExamples>(await send(`${API}/api/analysis/worked-examples`));
}
