import type { Answer, Status } from "../types";
import { Badge, type Tone } from "./Badge";

const LABELS: Record<Status, { tone: Tone; text: string }> = {
  ANSWERED: { tone: "green", text: "Answered from your documents" },
  PARTIALLY_SUPPORTED: { tone: "amber", text: "Partly answered" },
  NOT_FOUND: { tone: "grey", text: "Not found in the documents" },
  OUT_OF_SCOPE: { tone: "grey", text: "Outside what this can do" },
  BLOCKED: { tone: "red", text: "Request refused" },
  SYSTEM_ERROR: { tone: "red", text: "Service problem" },
};

export function statusLabel(s: Status) {
  return LABELS[s];
}

interface Props {
  answer: Answer;
  active: number | null;
  onCite: (n: number) => void;
  onShowPipeline: () => void;
}

export function AnswerView({ answer, active, onCite, onShowPipeline }: Props) {
  const label = LABELS[answer.status];
  const hasClaims = answer.claims.length > 0;
  return (
    <div className="answer">
      {hasClaims ? (
        <div className="claims">
          {answer.claims.map((c, i) => (
            <p key={i}>
              {c.text}
              {c.citations.map((n) => (
                <button
                  key={n}
                  type="button"
                  className={`chip${active === n ? " chip-active" : ""}`}
                  aria-label={`Show source ${n}`}
                  onClick={() => onCite(n)}
                >
                  {n}
                </button>
              ))}
            </p>
          ))}
        </div>
      ) : (
        <p className="notice">{answer.notice || label.text}</p>
      )}
      {hasClaims && answer.status === "PARTIALLY_SUPPORTED" && (
        <p className="notice">
          {answer.missing ? `Not covered by the documents: ${answer.missing}` : answer.notice}
        </p>
      )}
      <div className="answer-meta">
        <Badge tone={label.tone}>{label.text}</Badge>
        {hasClaims && (
          <Badge tone="green">
            ✓ {answer.claims.length} {answer.claims.length === 1 ? "claim" : "claims"} verified
          </Badge>
        )}
        {answer.removed_claims > 0 && (
          <Badge tone="amber">
            {answer.removed_claims} unsupported {answer.removed_claims === 1 ? "claim" : "claims"}{" "}
            removed
          </Badge>
        )}
        {answer.citations.length > 0 && (
          <Badge tone="blue">
            {answer.citations.length} {answer.citations.length === 1 ? "source" : "sources"}
          </Badge>
        )}
        {answer.cached && <Badge tone="grey">from cache</Badge>}
        <button type="button" className="link" onClick={onShowPipeline}>
          Show pipeline
        </button>
      </div>
    </div>
  );
}
