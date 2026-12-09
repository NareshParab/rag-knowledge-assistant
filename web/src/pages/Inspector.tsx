import { useState } from "react";
import { api } from "../api";
import { Badge, type Tone } from "../components/Badge";
import type { Answer, Hit, KnowledgeBase } from "../types";

type Obj = Record<string, unknown>;
const obj = (v: unknown): Obj => (v && typeof v === "object" ? (v as Obj) : {});
const num = (v: unknown): number | null => (typeof v === "number" ? v : null);
const ms = (v: unknown) => (typeof v === "number" ? `${Math.round(v)} ms` : "—");

interface Stage {
  id: string;
  title: string;
  tone: Tone;
  verdict: string;
  lines: string[];
  time?: string;
}

/** Turns the raw trace into plain-language stage cards. Exported for tests. */
export function buildStages(trace: Obj): Stage[] {
  const stages: Stage[] = [];
  const route = typeof trace.route === "string" ? trace.route : "";
  if (route) {
    const ok = route === "ANSWER";
    stages.push({
      id: "guard",
      title: "1. Guard",
      tone: ok ? "green" : "red",
      verdict: ok ? "Allowed" : `Stopped: ${route.toLowerCase().replace(/_/g, " ")}`,
      lines: [ok ? "The question is on topic and safe to answer." : "The pipeline stopped here, nothing else ran."],
    });
  }
  const cond = obj(trace.condense);
  if ("used" in cond) {
    stages.push({
      id: "rewrite",
      title: "2. Question rewrite",
      tone: cond.used ? "blue" : "grey",
      verdict: cond.used ? "Rewritten using chat history" : "Not needed",
      lines: [String(cond.reason ?? "")],
    });
  }
  const r = obj(trace.retrieval);
  if (Object.keys(r).length) {
    const t = obj(r.timings_ms);
    const exp = Array.isArray(r.expansions) ? r.expansions.length : 0;
    stages.push({
      id: "search",
      title: "3. Search",
      tone: "blue",
      verdict: `${num(r.keyword_candidates) ?? 0} keyword + ${num(r.vector_candidates) ?? 0} meaning matches`,
      lines: [
        `Mode: ${String(r.mode)} (keywords and meaning, merged by rank)`,
        exp ? `${exp} glossary expansion${exp === 1 ? "" : "s"} added` : "No glossary expansion",
        r.reranked ? `Re-ranked by ${String(r.rerank_model)}` : "No re-ranking",
      ],
      time: ms(t.total_ms),
    });
  }
  const g = obj(trace.gate);
  if (Object.keys(g).length) {
    stages.push({
      id: "gate",
      title: "4. Evidence check",
      tone: g.passed ? "green" : "amber",
      verdict: g.passed ? "Enough evidence" : "Not enough evidence, so no answer is generated",
      lines: [
        `Best ${String(g.signal)} score ${num(g.value)?.toFixed(2) ?? "—"} against the minimum ${num(g.threshold)?.toFixed(2) ?? "—"}`,
      ],
    });
  }
  if (Array.isArray(trace.evidence)) {
    stages.push({
      id: "evidence",
      title: "5. Passages sent to the model",
      tone: "grey",
      verdict: `${trace.evidence.length} passage${trace.evidence.length === 1 ? "" : "s"}`,
      lines: ["Only these passages are shown to the model."],
    });
  }
  const gen = obj(trace.generation);
  if (Object.keys(gen).length) {
    const failed = Boolean(gen.error) || num(gen.error_status) != null;
    stages.push({
      id: "model",
      title: "6. Model",
      tone: failed ? "red" : "green",
      verdict: failed ? "Model unavailable" : "Draft written",
      lines: [
        failed ? String(gen.error ?? gen.error_reason ?? "The model returned an error.") : `${String(gen.model)}, ${String(gen.attempts)} attempt(s)`,
      ],
      time: ms(gen.latency_ms),
    });
  }
  const v = obj(trace.verification);
  if ("kept" in v) {
    const removed = Array.isArray(v.removed) ? (v.removed as string[]) : [];
    stages.push({
      id: "verify",
      title: "7. Verifier",
      tone: removed.length ? "amber" : "green",
      verdict: `${num(v.kept) ?? 0} claim(s) kept, ${removed.length} removed`,
      lines: removed.length
        ? [`Removed because: ${removed.join(", ").replace(/_/g, " ")}`]
        : ["Every claim has a quote found word for word in the source."],
    });
  }
  const ent = obj(trace.entailment);
  if (Array.isArray(ent.claims)) {
    const checked = ent.claims as { verdict?: string }[];
    const bad = checked.filter((c) => c.verdict && c.verdict !== "ok").length;
    stages.push({
      id: "entail",
      title: "8. Support check",
      tone: bad ? "amber" : "green",
      verdict: bad ? `${bad} of ${checked.length} claim(s) not supported` : `${checked.length} claim(s) supported`,
      lines: [
        "A small language-inference model reads each claim with its cited sentence and checks that the sentence really supports it (not just that the words match).",
      ],
      time: ms(ent.latency_ms),
    });
  }
  return stages;
}

export function Inspector({
  kb,
  lastQuestion,
  noModel,
}: {
  kb: KnowledgeBase | null;
  lastQuestion: string;
  noModel: boolean;
}) {
  const [q, setQ] = useState(lastQuestion);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [hits, setHits] = useState<Hit[]>([]);

  async function run() {
    if (!kb || !q.trim() || busy) return;
    setBusy(true);
    setErr("");
    try {
      const [a, s] = await Promise.all([api.ask(kb.id, q.trim(), []), api.search(kb.id, q.trim())]);
      setAnswer(a);
      setHits(s.hits);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  const stages = answer ? buildStages(answer.trace) : [];
  const total = answer ? num(answer.trace.total_ms) : null;

  return (
    <main className="page">
      <header className="page-head">
        <h1>Pipeline inspector</h1>
      </header>
      <p className="muted">See what happened to a question at every step, and why it was answered or refused.</p>
      {!kb && <div className="banner banner-amber">Create a knowledge base first.</div>}
      {noModel && (
        <div className="banner banner-blue">
          No language model is connected, so the steps after the evidence check will not run.
        </div>
      )}
      <form
        className="card inspect-form"
        onSubmit={(e) => {
          e.preventDefault();
          void run();
        }}
      >
        <input
          aria-label="Question to inspect"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Type a question to inspect…"
        />
        <button className="btn btn-primary" type="submit" disabled={!kb || !q.trim() || busy}>
          {busy ? "Running…" : "Inspect"}
        </button>
      </form>
      {err && <div className="banner banner-red">{err}</div>}
      {answer && (
        <>
          <div className="card">
            <strong>Result: </strong>
            <Badge tone={answer.status === "ANSWERED" ? "green" : answer.status === "PARTIALLY_SUPPORTED" ? "amber" : "grey"}>
              {answer.status.replace(/_/g, " ").toLowerCase()}
            </Badge>{" "}
            {answer.cached && <Badge tone="blue">from saved answers</Badge>}{" "}
            {total != null && <span className="muted small">total {ms(total)}</span>}
            {answer.text && <p>{answer.text}</p>}
            {!answer.text && answer.notice && <p className="muted">{answer.notice}</p>}
          </div>
          {answer.cached && (
            <div className="banner banner-blue">
              This answer was saved from an earlier run, so the steps below are from that run.
            </div>
          )}
          <ol className="stages" aria-label="Pipeline stages">
            {stages.map((s) => (
              <li key={s.id} className="card pstage">
                <div className="stage-top">
                  <strong>{s.title}</strong>
                  <Badge tone={s.tone}>{s.verdict}</Badge>
                  {s.time && <span className="muted small">{s.time}</span>}
                </div>
                {s.lines.filter(Boolean).map((l) => (
                  <p key={l} className="small muted">
                    {l}
                  </p>
                ))}
              </li>
            ))}
          </ol>
          {hits.length > 0 && (
            <section className="card" aria-label="Retrieved passages">
              <h2>Retrieved passages</h2>
              <p className="muted small">
                Keyword and meaning ranks come first; the re-ranker then picks the final order.
              </p>
              <table className="table">
                <thead>
                  <tr>
                    <th>Final</th>
                    <th>Passage</th>
                    <th>Keyword rank</th>
                    <th>Meaning rank</th>
                    <th>Re-rank score</th>
                  </tr>
                </thead>
                <tbody>
                  {hits.map((h, i) => (
                    <tr key={h.chunk_id}>
                      <td>{i + 1}</td>
                      <td>
                        <strong className="small">{h.section_path || h.filename}</strong>
                        <div className="small muted">{h.text}</div>
                      </td>
                      <td>{h.keyword_rank ?? "—"}</td>
                      <td>{h.vector_rank ?? "—"}</td>
                      <td>{h.rerank_score != null ? h.rerank_score.toFixed(2) : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}
        </>
      )}
    </main>
  );
}
