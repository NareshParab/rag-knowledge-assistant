import type {
  Answer,
  AppStatus,
  DocumentRow,
  EvalDetail,
  EvalRun,
  KnowledgeBase,
  PassageView,
  SearchOut,
  UploadResult,
} from "./types";

const TOKEN_KEY = "rag.token";

export const token = {
  get: () => sessionStorage.getItem(TOKEN_KEY) ?? "",
  set: (v: string) => sessionStorage.setItem(TOKEN_KEY, v),
  clear: () => sessionStorage.removeItem(TOKEN_KEY),
};

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

function headers(json = false): Record<string, string> {
  const h: Record<string, string> = {};
  const t = token.get();
  if (t) h.Authorization = `Bearer ${t}`;
  if (json) h["Content-Type"] = "application/json";
  return h;
}

async function detail(r: Response): Promise<string> {
  try {
    const body = await r.json();
    if (typeof body.detail === "string") return body.detail;
  } catch {
    /* not JSON */
  }
  return `Something went wrong (${r.status}).`;
}

async function request<T>(path: string, init: RequestInit = {}, json = false): Promise<T> {
  const r = await fetch(path, { ...init, headers: { ...headers(json), ...(init.headers ?? {}) } });
  if (!r.ok) throw new ApiError(r.status, await detail(r));
  if (r.status === 204) return undefined as T;
  return (await r.json()) as T;
}

export const api = {
  status: () => request<AppStatus>("/api/status"),
  listKbs: () => request<KnowledgeBase[]>("/api/knowledge-bases"),
  createKb: (name: string, description: string) =>
    request<KnowledgeBase>(
      "/api/knowledge-bases",
      { method: "POST", body: JSON.stringify({ name, description }) },
      true,
    ),
  deleteKb: (id: number) => request<void>(`/api/knowledge-bases/${id}`, { method: "DELETE" }),
  startReplacement: (id: number) =>
    request<KnowledgeBase>(`/api/knowledge-bases/${id}/versions`, { method: "POST" }),
  activate: (versionId: number) =>
    request<KnowledgeBase>(`/api/versions/${versionId}/activate`, { method: "POST" }),
  discard: (versionId: number) =>
    request<void>(`/api/versions/${versionId}`, { method: "DELETE" }),
  documents: (kbId: number) => request<DocumentRow[]>(`/api/knowledge-bases/${kbId}/documents`),
  deleteDocument: (id: number) => request<void>(`/api/documents/${id}`, { method: "DELETE" }),
  upload: async (kbId: number, file: File): Promise<UploadResult> => {
    const form = new FormData();
    form.append("file", file);
    const r = await fetch(`/api/knowledge-bases/${kbId}/documents`, {
      method: "POST",
      headers: headers(),
      body: form,
    });
    if (r.status === 413 || r.status === 409) throw new ApiError(r.status, await detail(r));
    if (!r.ok) throw new ApiError(r.status, await detail(r));
    return (await r.json()) as UploadResult;
  },
  search: (kbId: number, query: string) =>
    request<SearchOut>(
      `/api/knowledge-bases/${kbId}/search`,
      { method: "POST", body: JSON.stringify({ query, top_k: 8, rerank: true }) },
      true,
    ),
  evaluations: () => request<EvalRun[]>("/api/evaluations"),
  evaluation: (name: string) => request<EvalDetail>(`/api/evaluations/${encodeURIComponent(name)}`),
  chunk: (id: number, context = 1) => request<PassageView>(`/api/chunks/${id}?context=${context}`),
  ask: (kbId: number, question: string, history: { role: string; content: string }[]) =>
    request<Answer>(
      `/api/knowledge-bases/${kbId}/ask`,
      { method: "POST", body: JSON.stringify({ question, history }) },
      true,
    ),
};

export type AskEvent =
  | { type: "stage"; name: string }
  | { type: "answer"; answer: Answer }
  | { type: "error"; message: string }
  | { type: "done" };

/** Split server-sent-event text into events. Exported so it can be tested without a network. */
export function parseSse(buffer: string): { events: AskEvent[]; rest: string } {
  const events: AskEvent[] = [];
  const blocks = buffer.split("\n\n");
  const rest = blocks.pop() ?? "";
  for (const block of blocks) {
    let name = "";
    let data = "";
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) name = line.slice(6).trim();
      else if (line.startsWith("data:")) data += line.slice(5).trim();
    }
    if (!name) continue;
    let payload: unknown = {};
    try {
      payload = data ? JSON.parse(data) : {};
    } catch {
      continue;
    }
    const p = payload as Record<string, unknown>;
    if (name === "stage") events.push({ type: "stage", name: String(p.name ?? "") });
    else if (name === "answer") events.push({ type: "answer", answer: payload as Answer });
    else if (name === "error")
      events.push({ type: "error", message: String(p.detail ?? "The answer could not be produced.") });
    else if (name === "done") events.push({ type: "done" });
  }
  return { events, rest };
}

/** Ask with progress: calls onEvent for each stage, then the verified answer. */
export async function askStream(
  kbId: number,
  question: string,
  history: { role: string; content: string }[],
  onEvent: (e: AskEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const r = await fetch(`/api/knowledge-bases/${kbId}/ask/stream`, {
    method: "POST",
    headers: headers(true),
    body: JSON.stringify({ question, history }),
    signal,
  });
  if (!r.ok || !r.body) throw new ApiError(r.status, await detail(r));
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parsed = parseSse(buffer);
    buffer = parsed.rest;
    parsed.events.forEach(onEvent);
  }
}
