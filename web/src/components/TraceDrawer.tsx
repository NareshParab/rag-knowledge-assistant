import { useEffect, useRef } from "react";

interface Props {
  trace: Record<string, unknown>;
  onClose: () => void;
}

const ORDER = ["route", "condense", "retrieval", "gate", "evidence", "generation", "verification"];

/** A first look at what the pipeline did. The full inspector page comes later. */
export function TraceDrawer({ trace, onClose }: Props) {
  const closeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  const keys = [...ORDER.filter((k) => k in trace), ...Object.keys(trace).filter((k) => !ORDER.includes(k))];
  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div
        className="drawer"
        role="dialog"
        aria-modal="true"
        aria-label="Pipeline trace"
        onClick={(e) => e.stopPropagation()}
      >
        <header>
          <h2>What the pipeline did</h2>
          <button ref={closeRef} type="button" className="btn" onClick={onClose}>
            Close
          </button>
        </header>
        {keys.map((k) => (
          <section key={k}>
            <h3>{k}</h3>
            <pre>{JSON.stringify(trace[k], null, 2)}</pre>
          </section>
        ))}
      </div>
    </div>
  );
}
