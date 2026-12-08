import { describe, expect, it } from "vitest";
import { parseSse } from "./api";
import { historyFor, titleFrom } from "./conversations";
import { ago, bytes, modelName } from "./format";
import { findRanges } from "./highlight";
import type { Answer, Turn } from "./types";

describe("parseSse", () => {
  it("splits events and keeps an unfinished one for later", () => {
    const text =
      'event: stage\ndata: {"name":"searching"}\n\n' +
      'event: answer\ndata: {"status":"NOT_FOUND","claims":[],"citations":[]}\n\n' +
      "event: done\ndata: {}\n\nevent: sta";
    const { events, rest } = parseSse(text);
    expect(events.map((e) => e.type)).toEqual(["stage", "answer", "done"]);
    expect(events[0]).toEqual({ type: "stage", name: "searching" });
    expect(rest).toBe("event: sta");
  });

  it("reports a server error without any details", () => {
    const { events } = parseSse('event: error\ndata: {"detail":"The answer could not be produced."}\n\n');
    expect(events).toEqual([{ type: "error", message: "The answer could not be produced." }]);
  });

  it("ignores malformed events instead of failing", () => {
    const { events } = parseSse("event: answer\ndata: {not json\n\nevent: done\ndata: {}\n\n");
    expect(events.map((e) => e.type)).toEqual(["done"]);
  });
});

describe("findRanges", () => {
  const text = "The penalty is 250 euro for each week of delay.\n\nFiling is due by 30 September.";
  it("finds a verbatim quote even across line breaks and case", () => {
    const r = findRanges(text, "250 EURO for each week");
    expect(r).toHaveLength(1);
  });
  it("handles quotes made of pieces joined by an ellipsis", () => {
    expect(findRanges(text, "The penalty is 250 euro … due by 30 September")).toHaveLength(2);
  });
  it("finds nothing for a missing, empty or tiny quote", () => {
    expect(findRanges(text, "something else entirely")).toEqual([]);
    expect(findRanges(text, null)).toEqual([]);
    expect(findRanges(text, "a b")).toEqual([]);
  });
});

describe("conversations", () => {
  const answered = (q: string, text: string, status: Answer["status"] = "ANSWERED"): Turn => ({
    id: q,
    question: q,
    answer: { status, text, claims: [], citations: [], notice: "", missing: null, removed_claims: 0, cached: false, trace: {} },
  });
  it("shortens long titles", () => {
    expect(titleFrom("  What   is  the penalty? ")).toBe("What is the penalty?");
    expect(titleFrom("x".repeat(100))).toHaveLength(48);
  });
  it("sends only answered turns as history, newest few", () => {
    const turns = [
      answered("q1", "a1"),
      answered("q2", "n", "NOT_FOUND"),
      answered("q3", "a3"),
      { id: "q4", question: "q4" } as Turn,
    ];
    expect(historyFor(turns).map((h) => h.content)).toEqual(["q1", "a1", "q3", "a3"]);
    expect(historyFor([])).toEqual([]);
  });
});

describe("format", () => {
  it("describes time and sizes simply", () => {
    const now = Date.parse("2026-12-05T12:00:00Z");
    expect(ago("2026-12-05T11:59:30Z", now)).toBe("just now");
    expect(ago("2026-12-05T10:00:00Z", now)).toBe("2 h ago");
    expect(ago("2026-12-03T12:00:00Z", now)).toBe("2 days ago");
    expect(ago(null, now)).toBe("—");
    expect(bytes(26 * 1024 * 1024)).toBe("26 MB");
    expect(modelName("BAAI/bge-small-en-v1.5")).toBe("bge-small-en-v1.5");
  });
});
