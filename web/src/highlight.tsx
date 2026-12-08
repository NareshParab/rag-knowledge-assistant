import type { ReactNode } from "react";

const ELLIPSIS = /…|\.\.\./;

function norm(s: string): string {
  return s.replace(/[‘’]/g, "'").replace(/[“”]/g, '"').replace(/\s+/g, " ");
}

/** Where each quote segment occurs in the text. Quotes may contain "…" between verbatim pieces. */
export function findRanges(text: string, quote: string | null | undefined): [number, number][] {
  if (!quote) return [];
  const hay = norm(text).toLowerCase();
  const ranges: [number, number][] = [];
  for (const part of quote.split(ELLIPSIS)) {
    const needle = norm(part).trim().toLowerCase();
    if (needle.length < 8) continue;
    const at = hay.indexOf(needle);
    if (at >= 0) ranges.push([at, at + needle.length]);
  }
  return ranges.sort((a, b) => a[0] - b[0]);
}

/**
 * The text with the quoted parts marked. Built from React nodes, never from HTML strings, so a
 * document can not inject markup into the page. Works on the whitespace-normalised text.
 */
export function Highlighted({ text, quote }: { text: string; quote?: string | null }): ReactNode {
  const flat = norm(text);
  const ranges = findRanges(text, quote);
  if (ranges.length === 0) return flat;
  const out: ReactNode[] = [];
  let pos = 0;
  ranges.forEach(([a, b], i) => {
    if (a < pos) return; // overlapping segment already covered
    if (a > pos) out.push(flat.slice(pos, a));
    out.push(<mark key={i}>{flat.slice(a, b)}</mark>);
    pos = b;
  });
  if (pos < flat.length) out.push(flat.slice(pos));
  return out;
}
