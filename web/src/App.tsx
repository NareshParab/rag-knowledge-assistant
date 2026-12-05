import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError, api, token } from "./api";
import { TokenPrompt } from "./components/TokenPrompt";
import { loadConversations, newConversation, saveConversations } from "./conversations";
import { Chat } from "./pages/Chat";
import { Knowledge } from "./pages/Knowledge";
import { Soon } from "./pages/Soon";
import type { AppStatus, Conversation, KnowledgeBase } from "./types";

type Page = "chat" | "inspector" | "knowledge" | "evaluation";

const NAV: { id: Page; label: string }[] = [
  { id: "chat", label: "Chat" },
  { id: "inspector", label: "Pipeline inspector" },
  { id: "knowledge", label: "Knowledge base" },
  { id: "evaluation", label: "Evaluation" },
];

const KB_KEY = "rag.kb";

export default function App() {
  const [page, setPage] = useState<Page>("chat");
  const [status, setStatus] = useState<AppStatus | null>(null);
  const [kbs, setKbs] = useState<KnowledgeBase[]>([]);
  const [kbId, setKbId] = useState<number | null>(() => Number(localStorage.getItem(KB_KEY)) || null);
  const [convs, setConvs] = useState<Conversation[]>(() => loadConversations());
  const [convId, setConvId] = useState<string | null>(null);
  const [needToken, setNeedToken] = useState(false);
  const [wrongToken, setWrongToken] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [ready, setReady] = useState(false);

  const reload = useCallback(async () => {
    const list = await api.listKbs();
    setKbs(list);
    setKbId((cur) => (list.some((k) => k.id === cur) ? cur : (list[0]?.id ?? null)));
  }, []);

  const boot = useCallback(async () => {
    setLoadError("");
    try {
      setStatus(await api.status());
      await reload();
      setNeedToken(false);
      setWrongToken(false);
      setReady(true);
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) {
        setWrongToken(Boolean(token.get()));
        setNeedToken(true);
      } else {
        setLoadError("Could not reach the server. Is it running? Start it with: uv run python -m rag");
      }
      setReady(true);
    }
  }, [reload]);

  useEffect(() => {
    void boot();
  }, [boot]);

  useEffect(() => {
    if (kbId != null) localStorage.setItem(KB_KEY, String(kbId));
  }, [kbId]);

  useEffect(() => {
    saveConversations(convs);
  }, [convs]);

  const kb = useMemo(() => kbs.find((k) => k.id === kbId) ?? null, [kbs, kbId]);
  const mine = useMemo(
    () => convs.filter((c) => c.kbId === kbId).sort((a, b) => b.updated - a.updated),
    [convs, kbId],
  );
  const current = mine.find((c) => c.id === convId) ?? null;

  function startChat() {
    if (kbId == null) return;
    const empty = mine.find((c) => c.turns.length === 0);
    if (empty) {
      setConvId(empty.id);
    } else {
      const c = newConversation(kbId);
      setConvs((all) => [c, ...all]);
      setConvId(c.id);
    }
    setPage("chat");
  }

  function change(c: Conversation) {
    setConvs((all) => (all.some((x) => x.id === c.id) ? all.map((x) => (x.id === c.id ? c : x)) : [c, ...all]));
  }

  // Always have a conversation open for the chosen knowledge base.
  useEffect(() => {
    if (kbId == null || current) return;
    const latest = mine[0];
    if (latest) {
      setConvId(latest.id);
    } else {
      const c = newConversation(kbId);
      setConvs((all) => [c, ...all]);
      setConvId(c.id);
    }
  }, [kbId, current, mine]);

  const active = current;

  if (needToken) {
    return (
      <TokenPrompt
        wrong={wrongToken}
        onSubmit={(t) => {
          token.set(t);
          void boot();
        }}
      />
    );
  }
  if (!ready) return <div className="gate muted">Loading…</div>;

  const activeVersion = kb?.versions.find((v) => v.id === kb.active_version_id);

  return (
    <div className="shell">
      <nav className="sidebar" aria-label="Main">
        <div className="brand">
          <span className="logo" aria-hidden />
          <strong>RAG Assistant</strong>
        </div>
        <div className="kb-card">
          <span className="eyebrow">Knowledge base</span>
          {kbs.length > 1 ? (
            <select aria-label="Knowledge base" value={kbId ?? ""} onChange={(e) => setKbId(Number(e.target.value))}>
              {kbs.map((k) => (
                <option key={k.id} value={k.id}>
                  {k.name}
                </option>
              ))}
            </select>
          ) : (
            <strong>{kb?.name ?? "None yet"}</strong>
          )}
          {kb && (
            <span className="muted small">
              {activeVersion?.documents ?? 0} documents · v{activeVersion?.number ?? "–"} active
            </span>
          )}
        </div>
        <ul className="nav">
          {NAV.map((n) => (
            <li key={n.id}>
              <button
                type="button"
                className={page === n.id ? "nav-on" : ""}
                aria-current={page === n.id ? "page" : undefined}
                onClick={() => setPage(n.id)}
              >
                {n.label}
              </button>
            </li>
          ))}
        </ul>
        {mine.some((c) => c.turns.length > 0) && (
          <>
            <span className="eyebrow">Recent chats</span>
            <ul className="recent">
              {mine
                .filter((c) => c.turns.length > 0)
                .slice(0, 8)
                .map((c) => (
                  <li key={c.id}>
                    <button
                      type="button"
                      className={c.id === convId && page === "chat" ? "nav-on" : ""}
                      onClick={() => {
                        setConvId(c.id);
                        setPage("chat");
                      }}
                    >
                      {c.title}
                    </button>
                  </li>
                ))}
            </ul>
          </>
        )}
        <div className="foot">
          <button type="button" className="btn" onClick={startChat} disabled={kbId == null}>
            New chat
          </button>
          <p className="muted small">
            Runs locally · answers only from your documents
            {status?.model ? ` · ${status.model}` : ""}
          </p>
        </div>
      </nav>
      <div className="content">
        {loadError && <div className="banner banner-red">{loadError}</div>}
        {page === "chat" && active && (
          <Chat
            key={active.id}
            kb={kb}
            status={status}
            conversation={active}
            onChange={change}
            onOpenKnowledge={() => setPage("knowledge")}
          />
        )}
        {page === "chat" && !active && (
          <Chat
            kb={null}
            status={status}
            conversation={newConversation(0)}
            onChange={() => undefined}
            onOpenKnowledge={() => setPage("knowledge")}
          />
        )}
        {page === "knowledge" && (
          <Knowledge kbs={kbs} kb={kb} status={status} onSelect={setKbId} onReload={reload} />
        )}
        {page === "inspector" && (
          <Soon
            title="Pipeline inspector"
            text="Step through every stage of a question: the guard, search, reranking, the evidence gate, the model and the verifier."
          />
        )}
        {page === "evaluation" && (
          <Soon
            title="Evaluation"
            text="Accuracy, refusal and citation results from the saved real-model runs."
          />
        )}
      </div>
    </div>
  );

}
