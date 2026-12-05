import type { Answer } from "../types";
import { Highlighted } from "../highlight";

interface Props {
  answer: Answer | null;
  active: number | null;
  onSelect: (n: number) => void;
  onOpen: (chunkId: number, quote: string | null) => void;
}

function pages(a: number | null, b: number | null): string {
  if (a == null) return "";
  return b != null && b !== a ? `Pages ${a}-${b}` : `Page ${a}`;
}

export function SourcePanel({ answer, active, onSelect, onOpen }: Props) {
  if (!answer || answer.citations.length === 0) {
    return (
      <aside className="sources" aria-label="Sources">
        <h2>Sources</h2>
        <p className="muted">
          Citations appear here. Each one is a passage from your documents that an answer is checked
          against.
        </p>
      </aside>
    );
  }
  const quoteFor = (n: number) => answer.claims.find((c) => c.citations.includes(n))?.quote ?? null;
  return (
    <aside className="sources" aria-label="Sources">
      <h2>Sources</h2>
      {answer.citations.map((c) => {
        const meta = [pages(c.page_start, c.page_end), c.section_path && `Section: ${c.section_path}`]
          .filter(Boolean)
          .join(" · ");
        const quote = quoteFor(c.number);
        return (
          <article
            key={c.number}
            className={`source${active === c.number ? " source-active" : ""}`}
            onClick={() => onSelect(c.number)}
          >
            <h3>
              <span className="chip chip-static">{c.number}</span> {c.title || c.filename}
            </h3>
            {meta && <p className="muted small">{meta}</p>}
            <p className="snippet">
              <Highlighted text={c.snippet} quote={quote} />
            </p>
            <button type="button" className="link" onClick={() => onOpen(c.chunk_id, quote)}>
              Open source passage
            </button>
          </article>
        );
      })}
    </aside>
  );
}
