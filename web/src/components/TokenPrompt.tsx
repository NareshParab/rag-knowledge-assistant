import { useState } from "react";

export function TokenPrompt({ onSubmit, wrong }: { onSubmit: (t: string) => void; wrong: boolean }) {
  const [value, setValue] = useState("");
  return (
    <div className="gate">
      <form
        className="card form"
        onSubmit={(e) => {
          e.preventDefault();
          onSubmit(value.trim());
        }}
      >
        <h1>RAG Assistant</h1>
        <p className="muted">This server asks for an access token. It is kept only for this browser tab.</p>
        <label>
          Access token
          <input type="password" value={value} onChange={(e) => setValue(e.target.value)} autoFocus />
        </label>
        {wrong && <p className="error">That token was not accepted.</p>}
        <button type="submit" className="btn btn-primary" disabled={!value.trim()}>
          Continue
        </button>
      </form>
    </div>
  );
}
