import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Highlighted } from "../highlight";
import type { PassageView } from "../types";

interface Props {
  chunkId: number;
  quote: string | null;
  onClose: () => void;
}

export function PassageDrawer({ chunkId, quote, onClose }: Props) {
  const [data, setData] = useState<PassageView | null>(null);
  const [error, setError] = useState("");
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    let alive = true;
    api
      .chunk(chunkId, 1)
      .then((d) => alive && setData(d))
      .catch((e: Error) => alive && setError(e.message));
    return () => {
      alive = false;
    };
  }, [chunkId]);

  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div
        className="drawer"
        role="dialog"
        aria-modal="true"
        aria-label="Source passage"
        onClick={(e) => e.stopPropagation()}
      >
        <header>
          <div>
            <h2>{data ? data.title || data.filename : "Source passage"}</h2>
            {data && (
              <p className="muted small">
                {data.filename}
                {data.page_start != null && ` · page ${data.page_start}`}
                {data.section_path && ` · ${data.section_path}`}
              </p>
            )}
          </div>
          <button ref={closeRef} type="button" className="btn" onClick={onClose}>
            Close
          </button>
        </header>
        {error && <p className="error">{error}</p>}
        {!data && !error && <p className="muted">Loading…</p>}
        {data && (
          <div className="passage">
            {data.before.map((p) => (
              <p key={p.chunk_id} className="context">
                {p.text}
              </p>
            ))}
            <p className="focus">
              <Highlighted text={data.text} quote={quote} />
            </p>
            {data.after.map((p) => (
              <p key={p.chunk_id} className="context">
                {p.text}
              </p>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
