import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Evaluation } from "./pages/Evaluation";
import { Inspector, buildStages } from "./pages/Inspector";
import type { KnowledgeBase } from "./types";

const KB: KnowledgeBase = { id: 1, name: "K", description: "", active_version_id: 1, versions: [] };
const json = (b: unknown) => new Response(JSON.stringify(b), { status: 200, headers: { "content-type": "application/json" } });

afterEach(() => vi.unstubAllGlobals());

describe("buildStages", () => {
  it("explains a refusal at the guard and stops there", () => {
    const s = buildStages({ route: "INJECTION" });
    expect(s).toHaveLength(1);
    expect(s[0].tone).toBe("red");
    expect(s[0].verdict).toMatch(/stopped/i);
  });

  it("shows a failed evidence gate in amber with the numbers", () => {
    const s = buildStages({
      route: "ANSWER",
      gate: { signal: "rerank", threshold: 0.5, value: 0.12, passed: false },
    });
    const gate = s.find((x) => x.id === "gate");
    expect(gate?.tone).toBe("amber");
    expect(gate?.lines[0]).toContain("0.12");
    expect(gate?.lines[0]).toContain("0.50");
  });

  it("lists why the verifier removed claims", () => {
    const s = buildStages({ verification: { kept: 1, removed: ["quote_not_found"] } });
    expect(s[0].verdict).toBe("1 claim(s) kept, 1 removed");
    expect(s[0].lines[0]).toContain("quote not found");
  });

  it("shows the support check and counts claims it rejected", () => {
    const s = buildStages({
      verification: { kept: 0, removed: ["contradicted"] },
      entailment: { latency_ms: 31, claims: [{ verdict: "contradicted" }, { verdict: "ok" }] },
    });
    const e = s.find((x) => x.id === "entail");
    expect(e?.verdict).toBe("1 of 2 claim(s) not supported");
    expect(e?.tone).toBe("amber");
    expect(s[0].lines[0]).toContain("contradicted");
  });

  it("copes with an empty trace", () => {
    expect(buildStages({})).toEqual([]);
  });
});

describe("Inspector", () => {
  it("runs a question and shows stages and ranked passages", async () => {
    const answer = {
      status: "ANSWERED", text: "Hello", claims: [], citations: [], notice: "", missing: null,
      removed_claims: 0, cached: false,
      trace: { route: "ANSWER", gate: { signal: "rerank", threshold: 0.3, value: 0.9, passed: true }, total_ms: 1200 },
    };
    const hit = { chunk_id: 5, filename: "a.md", section_path: "Intro", text: "Some passage", score: 1, keyword_rank: 1, vector_rank: 2, vector_similarity: 0.8, fused_score: 0.1, pre_rerank_rank: 1, rerank_score: 0.91 };
    vi.stubGlobal("fetch", vi.fn(async (u: RequestInfo | URL) => (String(u).includes("/search") ? json({ hits: [hit], trace: {} }) : json(answer))));
    const user = userEvent.setup();
    render(<Inspector kb={KB} lastQuestion="What is Scope 1?" noModel={false} />);
    expect(screen.getByLabelText("Question to inspect")).toHaveValue("What is Scope 1?");
    await user.click(screen.getByRole("button", { name: "Inspect" }));
    const list = await screen.findByRole("list", { name: "Pipeline stages" });
    expect(within(list).getByText("Enough evidence")).toBeInTheDocument();
    const table = screen.getByRole("region", { name: "Retrieved passages" });
    expect(within(table).getByText("0.91")).toBeInTheDocument();
  });

  it("shows an error instead of crashing when the request fails", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ detail: "Too many requests." }), { status: 429 })));
    const user = userEvent.setup();
    render(<Inspector kb={KB} lastQuestion="x" noModel={false} />);
    await user.click(screen.getByRole("button", { name: "Inspect" }));
    expect(await screen.findByText(/too many requests/i)).toBeInTheDocument();
  });

  it("asks for a knowledge base first when there is none", () => {
    render(<Inspector kb={null} lastQuestion="" noModel />);
    expect(screen.getByText(/create a knowledge base first/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Inspect" })).toBeDisabled();
  });
});

describe("Evaluation", () => {
  const run = (name: string, acc: number) => ({
    name,
    meta: { created: "2026-12-05T08:00:00Z", model: "openai/gpt-oss-120b", questions: 52 },
    summary: { status_accuracy: acc, false_refusal_rate: 0, latency_p50_ms: 6500, latency_p95_ms: 29600 },
  });

  it("shows headline numbers, topics and the failures", async () => {
    vi.stubGlobal("fetch", vi.fn(async (u: RequestInfo | URL) =>
      String(u).endsWith("/api/evaluations")
        ? json([run("batch2", 0.94)])
        : json({ ...run("batch2", 0.94), by_type: { energy_audit: { questions: 9, status_accuracy: 0.78 } }, wrong: [{ id: "D096", expected: "ANSWERED", actual: "PARTIALLY_SUPPORTED", reason: "verifier removed 1: low_overlap" }] }),
    ));
    render(<Evaluation />);
    expect(await screen.findByText("94%")).toBeInTheDocument();
    expect(screen.getByText("6.5 s")).toBeInTheDocument();
    const topics = await screen.findByRole("region", { name: "By topic" });
    expect(within(topics).getByText("energy audit")).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("region", { name: "Questions that went wrong" })).toBeInTheDocument());
    expect(screen.getByText("D096")).toBeInTheDocument();
  });

  it("explains how to create a run when there are none", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json([])));
    render(<Evaluation />);
    expect(await screen.findByText("No saved runs yet")).toBeInTheDocument();
  });
});

describe("errorHint", () => {
  it("explains a rate limit and a rejected key in plain words", async () => {
    const { errorHint } = await import("./components/AnswerView");
    const base = { status: "SYSTEM_ERROR", text: "", claims: [], citations: [], notice: "", missing: null, removed_claims: 0, cached: false } as never;
    expect(errorHint({ ...(base as object), trace: { generation: { error_status: 429 } } } as never)).toMatch(/limit/i);
    expect(errorHint({ ...(base as object), trace: { generation: { error_status: 401 } } } as never)).toMatch(/key/i);
    expect(errorHint({ ...(base as object), trace: {} } as never)).toBe("");
  });
});
