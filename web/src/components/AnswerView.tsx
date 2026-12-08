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

/** A plain-language reason when the service failed, taken from the trace (never model text). */
export function errorHint(answer: Answer): string {
  const gen = answer.trace?.generation as { error_status?: number | null; error_reason?: string } | undefined;
  const status = gen?.error_status ?? null;
  if (status === 429) return "The model's free usage limit was reached. Wait a minute and ask again.";
  if (status === 401 || status === 403) return "The model rejected the API key. Check RAG_LLM_API_KEY in your .env file.";
  if (gen?.error_reason?.includes("json_validate_failed"))
    return "The model's reply could not be read. Please ask again.";
  return "";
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
        <>
          <p className="notice">{answer.notice || label.text}</p>
          {answer.status === "SYSTEM_ERROR" && errorHint(answer) && (
            <p className="notice">{errorHint(answer)}</p>
          )}
          {answer.status === "NOT_FOUND" && answer.missing && (
            <p className="notice">What the documents did not cover: {answer.missing}</p>
          )}
        </>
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
