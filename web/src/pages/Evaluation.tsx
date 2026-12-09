import { useEffect, useState } from "react";
import { api } from "../api";
import { Badge } from "../components/Badge";
import { modelName } from "../format";
import type { EvalDetail, EvalRun } from "../types";

const pct = (v?: number | null) => (v == null ? "—" : `${Math.round(v * 100)}%`);

const TILES: { key: keyof EvalRun["summary"]; label: string; good: "high" | "low"; hint: string }[] = [
  { key: "status_accuracy", label: "Correct outcome", good: "high", hint: "Answered, refused or partial, as expected" },
  { key: "grounded_correct", label: "Grounded and correct", good: "high", hint: "Answers that match the reference" },
  { key: "correct_abstention", label: "Correct refusals", good: "high", hint: "Refused when it should" },
  { key: "false_refusal_rate", label: "False refusals", good: "low", hint: "Refused although the answer exists" },
  { key: "unsupported_claim_rate", label: "Unsupported claims", good: "low", hint: "Claims the verifier had to remove" },
  { key: "citation_precision", label: "Citation precision", good: "high", hint: "Citations that point to the right passage" },
];

function Bar({ value }: { value: number }) {
  return (
    <div className="bar" role="img" aria-label={`${Math.round(value * 100)} percent`}>
      <div style={{ width: `${Math.round(value * 100)}%` }} />
    </div>
  );
}

export function Evaluation() {
  const [runs, setRuns] = useState<EvalRun[] | null>(null);
  const [sel, setSel] = useState("");
  const [detail, setDetail] = useState<EvalDetail | null>(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    api
      .evaluations()
      .then((r) => {
        setRuns(r);
        const biggest = [...r].sort((a, b) => (b.meta.questions ?? 0) - (a.meta.questions ?? 0))[0];
        if (biggest) setSel(biggest.name);
      })
      .catch(() => setErr("Could not load the saved evaluation runs."));
  }, []);

  useEffect(() => {
    if (!sel) return;
    let live = true;
    api
      .evaluation(sel)
      .then((d) => live && setDetail(d))
      .catch(() => live && setErr("Could not load that run."));
    return () => {
      live = false;
    };
  }, [sel]);

  if (err) return <main className="page"><div className="banner banner-red">{err}</div></main>;
  if (!runs) return <main className="page muted">Loading…</main>;
  if (runs.length === 0)
    return (
      <main className="page">
        <header className="page-head"><h1>Evaluation</h1></header>
        <div className="empty">
          <h2>No saved runs yet</h2>
          <p>Run an evaluation with <code>--save my-run</code> and it will appear here.</p>
        </div>
      </main>
    );

  const run = detail?.name === sel ? detail : runs.find((r) => r.name === sel);
  const types = Object.entries(detail?.by_type ?? {}).sort((a, b) => a[1].status_accuracy - b[1].status_accuracy);
  return (
    <main className="page">
      <header className="page-head">
        <h1>Evaluation</h1>
        <label className="small">
          Run{" "}
          <select value={sel} onChange={(e) => setSel(e.target.value)} aria-label="Evaluation run">
            {runs.map((r) => (
              <option key={r.name} value={r.name}>
                {r.name} · {r.meta.questions ?? "?"} questions
              </option>
            ))}
          </select>
        </label>
      </header>
      {run && (
        <>
          <p className="muted">
            Model <strong>{modelName(run.meta.model)}</strong> · {run.meta.questions ?? "?"} questions
            {run.meta.note ? ` · ${run.meta.note}` : ""}
          </p>
          <div className="tiles">
            {TILES.map((t) => {
              const v = run.summary[t.key];
              const bad = v != null && (t.good === "high" ? v < 0.9 : v > 0.1);
              return (
                <div key={t.key} className="card tile">
                  <span className="eyebrow">{t.label}</span>
                  <strong className={bad ? "tile-bad" : "tile-ok"}>{pct(v)}</strong>
                  <span className="muted small">{t.hint}</span>
                </div>
              );
            })}
            <div className="card tile">
              <span className="eyebrow">Speed</span>
              <strong>{run.summary.latency_p50_ms != null ? `${(run.summary.latency_p50_ms / 1000).toFixed(1)} s` : "—"}</strong>
              <span className="muted small">
                typical · slowest 1 in 20: {run.summary.latency_p95_ms != null ? `${(run.summary.latency_p95_ms / 1000).toFixed(1)} s` : "—"}
              </span>
            </div>
          </div>
          {types.length > 0 && (
            <section className="card" aria-label="By topic">
              <h2>By topic</h2>
              <table className="table">
                <thead><tr><th>Topic</th><th>Questions</th><th>Correct outcome</th><th /></tr></thead>
                <tbody>
                  {types.map(([name, t]) => (
                    <tr key={name}>
                      <td>{name.replace(/_/g, " ")}</td>
                      <td>{t.questions}</td>
                      <td>{pct(t.status_accuracy)}</td>
                      <td className="barcell"><Bar value={t.status_accuracy} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}
          {Object.keys(detail?.by_kind ?? {}).length > 1 && (
            <section className="card" aria-label="By reasoning type">
              <h2>By reasoning type</h2>
              <p className="muted small">
                Multi-passage questions need several sentences; trap questions have a &quot;no&quot; or a
                qualified answer, where a claim that flips a real quote would be wrong.
              </p>
              <table className="table">
                <thead>
                  <tr><th>Type</th><th>Questions</th><th>Correct outcome</th><th>All evidence cited</th><th>Answer text right</th></tr>
                </thead>
                <tbody>
                  {Object.entries(detail?.by_kind ?? {}).map(([name, k]) => (
                    <tr key={name}>
                      <td>{name}</td>
                      <td>{k.questions}</td>
                      <td>{pct(k.status_accuracy)}</td>
                      <td>{pct(k.all_evidence_covered)}</td>
                      <td>{pct(k.answer_text_correct)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}
          {(detail?.wrong?.length ?? 0) > 0 && (
            <section className="card" aria-label="Questions that went wrong">
              <h2>Where it went wrong</h2>
              <p className="muted small">Shown so the weak spots are visible, not hidden.</p>
              <table className="table">
                <thead><tr><th>Question</th><th>Expected</th><th>Got</th><th>Why</th></tr></thead>
                <tbody>
                  {detail?.wrong?.map((w) => (
                    <tr key={w.id}>
                      <td>{w.id}</td>
                      <td><Badge tone="green">{w.expected.replace(/_/g, " ").toLowerCase()}</Badge></td>
                      <td><Badge tone="amber">{w.actual.replace(/_/g, " ").toLowerCase()}</Badge></td>
                      <td className="small muted">{w.reason}</td>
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
