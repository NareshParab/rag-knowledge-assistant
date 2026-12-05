import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import type { Answer, AppStatus, KnowledgeBase } from "./types";

const STATUS: AppStatus = {
  version: "0.1.0",
  model_configured: true,
  model: "test-model",
  embedder: "fake",
  reranker: "none",
  demo_mode: false,
  auth_required: false,
  limits: { max_upload_bytes: 1000000, max_documents_per_version: 200, ask_per_minute: 20, question_max_chars: 1000 },
};

const KB: KnowledgeBase = {
  id: 1,
  name: "Carbon rules",
  description: "",
  active_version_id: 10,
  versions: [
    { id: 10, kb_id: 1, number: 1, status: "ACTIVE", embedding_model: "BAAI/bge-small-en-v1.5", documents: 2, chunks: 40, activated_at: "2026-12-05T10:00:00Z" },
  ],
};

const ANSWER: Answer = {
  status: "ANSWERED",
  text: "The penalty is 250 euro a week. [1]",
  claims: [{ text: "The penalty is 250 euro a week.", citations: [1], quote: "250 euro for each week" }],
  citations: [
    { number: 1, label: "E1", chunk_id: 7, document_id: 3, filename: "penalties.md", title: "Penalties", section_path: "Late filing", page_start: null, page_end: null, snippet: "A vessel owner pays 250 euro for each week of delay." },
  ],
  notice: "",
  missing: null,
  removed_claims: 0,
  cached: false,
  trace: { route: "ANSWER" },
};

function sse(answer: Answer): string {
  return (
    'event: stage\ndata: {"name":"searching"}\n\n' +
    `event: answer\ndata: ${JSON.stringify(answer)}\n\n` +
    "event: done\ndata: {}\n\n"
  );
}

function mockFetch(handlers: Record<string, () => Response>) {
  const fn = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    for (const [key, h] of Object.entries(handlers)) if (url.includes(key)) return h();
    return new Response("{}", { status: 404 });
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
});
afterEach(() => vi.unstubAllGlobals());

describe("the app", () => {
  it("answers a question, shows a citation chip and opens the source", async () => {
    const fetchMock = mockFetch({
      "/api/status": () => json(STATUS),
      "/api/knowledge-bases/1/ask/stream": () => new Response(sse(ANSWER), { status: 200 }),
      "/api/knowledge-bases": () => json([KB]),
      "/api/chunks/7": () =>
        json({ chunk_id: 7, ordinal: 0, text: "A vessel owner pays 250 euro for each week of delay.", section_path: "Late filing", page_start: null, page_end: null, document_id: 3, filename: "penalties.md", title: "Penalties", kind: "md", before: [], after: [{ chunk_id: 8, ordinal: 1, text: "Next passage.", section_path: "", page_start: null, page_end: null }] }),
    });
    const user = userEvent.setup();
    render(<App />);
    const box = await screen.findByLabelText("Your question");
    await user.type(box, "What is the penalty?");
    await user.click(screen.getByRole("button", { name: "Send" }));

    expect(await screen.findByText(/The penalty is 250 euro a week\./)).toBeInTheDocument();
    expect(screen.getByText(/1 claim verified/)).toBeInTheDocument();
    const chip = screen.getByRole("button", { name: "Show source 1" });
    await user.click(chip);
    const sources = screen.getByLabelText("Sources");
    expect(within(sources).getByText("Penalties")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Open source passage" }));
    const drawer = await screen.findByRole("dialog", { name: "Source passage" });
    expect(await within(drawer).findByText("Next passage.")).toBeInTheDocument();
    expect(drawer.querySelector("mark")?.textContent?.toLowerCase()).toContain("250 euro for each week");

    const askCall = fetchMock.mock.calls.find((c) => String(c[0]).includes("/ask/stream"));
    const init = (askCall as unknown as [string, RequestInit])[1];
    expect(JSON.parse(String(init.body))).toEqual({ question: "What is the penalty?", history: [] });
  });

  it("shows a refusal as a refusal, not as an answer", async () => {
    const refusal: Answer = { ...ANSWER, status: "NOT_FOUND", text: "", claims: [], citations: [], notice: "I could not find this in your documents." };
    mockFetch({
      "/api/status": () => json(STATUS),
      "/api/knowledge-bases/1/ask/stream": () => new Response(sse(refusal), { status: 200 }),
      "/api/knowledge-bases": () => json([KB]),
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(await screen.findByLabelText("Your question"), "Who won the cup?{Enter}");
    expect(await screen.findByText("I could not find this in your documents.")).toBeInTheDocument();
    expect(screen.getByText("Not found in the documents")).toBeInTheDocument();
    expect(screen.queryByText(/verified/)).not.toBeInTheDocument();
  });

  it("explains a rate limit in plain words", async () => {
    mockFetch({
      "/api/status": () => json(STATUS),
      "/api/knowledge-bases/1/ask/stream": () => json({ detail: "Too many questions. Please wait a moment." }, 429),
      "/api/knowledge-bases": () => json([KB]),
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(await screen.findByLabelText("Your question"), "hello there{Enter}");
    expect(await screen.findByText(/Too many questions in a short time/)).toBeInTheDocument();
  });

  it("warns when no language model is connected", async () => {
    mockFetch({
      "/api/status": () => json({ ...STATUS, model_configured: false, model: null }),
      "/api/knowledge-bases": () => json([KB]),
    });
    render(<App />);
    expect(await screen.findByText(/No language model is connected/)).toBeInTheDocument();
  });

  it("asks for a token when the server requires one and retries with it", async () => {
    let authed = false;
    const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const auth = (init?.headers as Record<string, string> | undefined)?.Authorization;
      authed = auth === "Bearer s3cret";
      if (!authed) return json({ detail: "Authentication required." }, 401);
      return url.includes("/api/status") ? json(STATUS) : json([KB]);
    });
    vi.stubGlobal("fetch", fn);
    const user = userEvent.setup();
    render(<App />);
    await user.type(await screen.findByLabelText("Access token"), "s3cret");
    await user.click(screen.getByRole("button", { name: "Continue" }));
    expect(await screen.findByLabelText("Your question")).toBeInTheDocument();
    expect(sessionStorage.getItem("rag.token")).toBe("s3cret");
  });

  it("tells the user how to start the server when it cannot be reached", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("network"))));
    render(<App />);
    expect(await screen.findByText(/Could not reach the server/)).toBeInTheDocument();
  });

  it("hides every change control in read-only demo mode", async () => {
    mockFetch({
      "/api/status": () => json({ ...STATUS, demo_mode: true }),
      "/api/knowledge-bases/1/documents": () => json([]),
      "/api/knowledge-bases": () => json([KB]),
    });
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Knowledge base" }));
    await screen.findByText(/Read-only demo/);
    expect(screen.queryByText(/Drop files here/)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Replace all documents" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "New knowledge base" })).not.toBeInTheDocument();
  });

  it("starts a replacement and offers to activate the new version", async () => {
    const building: KnowledgeBase = {
      ...KB,
      versions: [
        { id: 11, kb_id: 1, number: 2, status: "BUILDING", embedding_model: "m", documents: 1, chunks: 5 },
        ...KB.versions,
      ],
    };
    mockFetch({
      "/api/status": () => json(STATUS),
      "/api/knowledge-bases/1/documents": () => json([]),
      "/api/knowledge-bases": () => json([building]),
    });
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Knowledge base" }));
    expect(await screen.findByText(/A new version \(v2\) is being built/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Activate v2" })).toBeEnabled();
    await waitFor(() => expect(screen.queryByRole("button", { name: "Replace all documents" })).not.toBeInTheDocument());
  });
});
