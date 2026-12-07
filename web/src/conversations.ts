import type { Conversation, Turn } from "./types";

const STORAGE_SLOT = "rag.conversations.v1";
const MAX_CONVERSATIONS = 30;

export function loadConversations(): Conversation[] {
  try {
    const raw = localStorage.getItem(STORAGE_SLOT);
    return raw ? (JSON.parse(raw) as Conversation[]) : [];
  } catch {
    return [];
  }
}

export function saveConversations(all: Conversation[]): void {
  const keep = all
    .filter((c) => c.turns.some((t) => t.answer || t.error))
    .sort((a, b) => b.updated - a.updated)
    .slice(0, MAX_CONVERSATIONS);
  try {
    // Only finished turns are stored; an unfinished one would otherwise reload as "working".
    const clean = keep.map((c) => ({
      ...c,
      turns: c.turns.filter((t) => t.answer || t.error).map(({ stage: _s, ...t }) => t),
    }));
    localStorage.setItem(STORAGE_SLOT, JSON.stringify(clean));
  } catch {
    /* storage full or blocked: the conversation simply is not remembered */
  }
}

export function newConversation(kbId: number): Conversation {
  return { id: crypto.randomUUID(), kbId, title: "New chat", updated: Date.now(), turns: [] };
}

export function titleFrom(question: string): string {
  const t = question.replace(/\s+/g, " ").trim();
  return t.length > 48 ? `${t.slice(0, 47)}…` : t;
}

/** Previous finished turns, as the history the server uses to understand follow-up questions. */
export function historyFor(turns: Turn[], limit = 6): { role: string; content: string }[] {
  const done = turns.filter((t) => t.answer && t.answer.status === "ANSWERED").slice(-limit / 2);
  return done.flatMap((t) => [
    { role: "user", content: t.question.slice(0, 1000) },
    { role: "assistant", content: (t.answer?.text ?? "").slice(0, 1000) },
  ]);
}
