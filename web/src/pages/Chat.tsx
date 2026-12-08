import { useEffect, useRef, useState } from "react";
import { ApiError, askStream } from "../api";
import { AnswerView } from "../components/AnswerView";
import { PassageDrawer } from "../components/PassageDrawer";
import { SourcePanel } from "../components/SourcePanel";
import { TraceDrawer } from "../components/TraceDrawer";
import { historyFor, titleFrom } from "../conversations";
import type { Answer, AppStatus, Conversation, KnowledgeBase, Turn } from "../types";

const STAGES: Record<string, string> = {
  checking: "Checking the question…",
  searching: "Searching your documents…",
  cached: "Found a saved answer…",
  drafting: "Drafting from the evidence…",
  verifying: "Checking every claim against the sources…",
};

interface Props {
  kb: KnowledgeBase | null;
  status: AppStatus | null;
  conversation: Conversation;
  onChange: (c: Conversation) => void;
  onOpenKnowledge: () => void;
}

export function Chat({ kb, status, conversation, onChange, onOpenKnowledge }: Props) {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [active, setActive] = useState<number | null>(null);
  const [selected, setSelected] = useState<string | null>(null); // turn whose sources show
  const [passage, setPassage] = useState<{ id: number; quote: string | null } | null>(null);
  const [trace, setTrace] = useState<Record<string, unknown> | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const turnsRef = useRef<Turn[]>(conversation.turns);
  turnsRef.current = conversation.turns;
  const maxChars = status?.limits.question_max_chars ?? 1000;

  useEffect(() => {
    endRef.current?.scrollIntoView?.({ behavior: "smooth" });
  }, [conversation.turns.length, busy]);

  const lastAnswered = [...conversation.turns].reverse().find((t) => t.answer);
  const shown = conversation.turns.find((t) => t.id === selected)?.answer ?? lastAnswered?.answer ?? null;

  function update(turnId: string, patch: Partial<Turn>) {
    const turns = turnsRef.current.map((t) => (t.id === turnId ? { ...t, ...patch } : t));
    turnsRef.current = turns;
    onChange({ ...conversation, turns, updated: Date.now() });
  }

  async function send(text: string) {
    const q = text.trim();
    if (!q || busy || !kb) return;
    const turn: Turn = { id: crypto.randomUUID(), question: q, stage: "checking" };
    const history = historyFor(turnsRef.current);
    const turns = [...turnsRef.current, turn];
    turnsRef.current = turns;
    onChange({
      ...conversation,
      title: conversation.turns.length === 0 ? titleFrom(q) : conversation.title,
      turns,
      updated: Date.now(),
    });
    setQuestion("");
    setBusy(true);
    setSelected(null);
    try {
      let got = false;
      await askStream(kb.id, q, history, (e) => {
        if (e.type === "stage") update(turn.id, { stage: e.name });
        else if (e.type === "answer") {
          got = true;
          update(turn.id, { answer: e.answer, stage: undefined });
        } else if (e.type === "error") {
          got = true;
          update(turn.id, { error: e.message, stage: undefined });
        }
      });
      if (!got) update(turn.id, { error: "No answer came back.", stage: undefined });
    } catch (err) {
      const msg =
        err instanceof ApiError && err.status === 429
          ? "Too many questions in a short time. Please wait a moment and try again."
          : err instanceof ApiError
            ? err.message
            : "Could not reach the server.";
      update(turn.id, { error: msg, stage: undefined });
    } finally {
      setBusy(false);
    }
  }

  if (!kb) {
    return (
      <main className="page">
        <div className="empty">
          <h2>No knowledge base yet</h2>
          <p>Create one and upload your documents, then come back to ask questions.</p>
          <button type="button" className="btn btn-primary" onClick={onOpenKnowledge}>
            Set up a knowledge base
          </button>
        </div>
      </main>
    );
  }
  const noDocs = (kb.versions.find((v) => v.id === kb.active_version_id)?.documents ?? 0) === 0;

  return (
    <div className="chat-layout">
      <main className="chat">
        <div className="messages" aria-live="polite">
          {status && !status.model_configured && (
            <div className="banner banner-amber">
              No language model is connected, so questions can be searched but not answered. Set the
              RAG_LLM_* values in your .env file (see the README).
            </div>
          )}
          {noDocs && (
            <div className="banner banner-amber">
              This knowledge base has no documents yet.{" "}
              <button type="button" className="link" onClick={onOpenKnowledge}>
                Upload some
              </button>
            </div>
          )}
          {conversation.turns.length === 0 && (
            <div className="empty">
              <h2>Ask about your documents</h2>
              <p>
                Answers come only from {kb.name}. Every claim is checked against the source text and
                cited, or the answer says it could not find it.
              </p>
            </div>
          )}
          {conversation.turns.map((t) => (
            <div key={t.id} className="turn">
              <div className="bubble-user">{t.question}</div>
              {t.stage && <p className="stage">{STAGES[t.stage] ?? "Working…"}</p>}
              {t.error && <p className="error">{t.error}</p>}
              {t.answer && (
                <AnswerView
                  answer={t.answer as Answer}
                  active={selected === t.id ? active : null}
                  onCite={(n) => {
                    setSelected(t.id);
                    setActive(n);
                  }}
                  onShowPipeline={() => setTrace(t.answer?.trace ?? {})}
                />
              )}
            </div>
          ))}
          <div ref={endRef} />
        </div>
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            void send(question);
          }}
        >
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value.slice(0, maxChars))}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void send(question);
              }
            }}
            placeholder="Ask a question about your documents…"
            aria-label="Your question"
            rows={1}
            maxLength={maxChars}
          />
          <button type="submit" className="btn btn-primary" disabled={busy || !question.trim()}>
            {busy ? "Working…" : "Send"}
          </button>
        </form>
      </main>
      <SourcePanel
        answer={shown}
        active={active}
        onSelect={setActive}
        onOpen={(id, quote) => setPassage({ id, quote })}
      />
      {passage && (
        <PassageDrawer chunkId={passage.id} quote={passage.quote} onClose={() => setPassage(null)} />
      )}
      {trace && <TraceDrawer trace={trace} onClose={() => setTrace(null)} />}
    </div>
  );
}
