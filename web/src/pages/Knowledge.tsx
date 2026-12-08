import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Badge } from "../components/Badge";
import { ago, bytes, modelName } from "../format";
import type { AppStatus, DocumentRow, KnowledgeBase, UploadResult } from "../types";

interface Props {
  kbs: KnowledgeBase[];
  kb: KnowledgeBase | null;
  status: AppStatus | null;
  onSelect: (id: number) => void;
  onReload: () => Promise<void>;
}

interface Outcome {
  name: string;
  result?: UploadResult;
  error?: string;
}

export function Knowledge({ kbs, kb, status, onSelect, onReload }: Props) {
  const [docs, setDocs] = useState<DocumentRow[]>([]);
  const [outcomes, setOutcomes] = useState<Outcome[]>([]);
  const [uploading, setUploading] = useState(false);
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [desc, setDesc] = useState("");
  const [error, setError] = useState("");
  const [confirm, setConfirm] = useState<"" | "delete" | "replace" | "discard">("");
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const demo = status?.demo_mode ?? false;

  const loadDocs = useCallback(async () => {
    if (!kb) return setDocs([]);
    try {
      setDocs(await api.documents(kb.id));
    } catch (e) {
      setError((e as Error).message);
    }
  }, [kb]);

  useEffect(() => {
    void loadDocs();
  }, [loadDocs, kb?.versions]);

  const building = kb?.versions.find((v) => v.status === "BUILDING") ?? null;
  const active = kb?.versions.find((v) => v.id === kb.active_version_id) ?? null;
  const shownVersion = building ?? active;

  async function guard(fn: () => Promise<unknown>) {
    setError("");
    try {
      await fn();
      await onReload();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setConfirm("");
    }
  }

  async function uploadFiles(files: FileList | File[]) {
    if (!kb || demo) return;
    setUploading(true);
    setError("");
    const list = Array.from(files);
    const results: Outcome[] = [];
    for (const f of list) {
      try {
        results.push({ name: f.name, result: await api.upload(kb.id, f) });
      } catch (e) {
        results.push({ name: f.name, error: (e as Error).message });
      }
      setOutcomes([...results]);
    }
    setUploading(false);
    await onReload();
    await loadDocs();
  }

  async function create() {
    if (!name.trim()) return;
    setError("");
    try {
      const made = await api.createKb(name.trim(), desc.trim());
      setCreating(false);
      setName("");
      setDesc("");
      await onReload();
      onSelect(made.id);
    } catch (e) {
      setError((e as Error).message);
    }
  }

  return (
    <main className="page">
      <header className="page-head">
        <h1>Knowledge base</h1>
        <div className="actions">
          {kbs.length > 1 && (
            <select
              aria-label="Choose knowledge base"
              value={kb?.id}
              onChange={(e) => onSelect(Number(e.target.value))}
            >
              {kbs.map((k) => (
                <option key={k.id} value={k.id}>
                  {k.name}
                </option>
              ))}
            </select>
          )}
          {!demo && (
            <button type="button" className="btn" onClick={() => setCreating(true)}>
              New knowledge base
            </button>
          )}
          {!demo && kb && !building && (
            <button type="button" className="btn btn-danger-outline" onClick={() => setConfirm("replace")}>
              Replace all documents
            </button>
          )}
        </div>
      </header>

      {demo && <div className="banner banner-amber">Read-only demo: uploads and changes are turned off.</div>}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {creating && (
        <form
          className="card form"
          onSubmit={(e) => {
            e.preventDefault();
            void create();
          }}
        >
          <h2>New knowledge base</h2>
          <label>
            Name
            <input value={name} maxLength={120} onChange={(e) => setName(e.target.value)} autoFocus />
          </label>
          <label>
            Description (optional)
            <input value={desc} maxLength={1000} onChange={(e) => setDesc(e.target.value)} />
          </label>
          <div className="actions">
            <button type="submit" className="btn btn-primary" disabled={!name.trim()}>
              Create
            </button>
            <button type="button" className="btn" onClick={() => setCreating(false)}>
              Cancel
            </button>
          </div>
        </form>
      )}

      {!kb && !creating && (
        <div className="empty">
          <h2>No knowledge base yet</h2>
          <p>A knowledge base is a set of documents the assistant answers from.</p>
          {!demo && (
            <button type="button" className="btn btn-primary" onClick={() => setCreating(true)}>
              Create your first knowledge base
            </button>
          )}
        </div>
      )}

      {kb && (
        <>
          <section className="card kb-head">
            <div>
              <h2>
                {kb.name}{" "}
                {active && <Badge tone="green">Active · v{active.number}</Badge>}
                {building && <Badge tone="amber">Building · v{building.number}</Badge>}
              </h2>
              <p className="muted">
                {kb.description ||
                  "Replacing swaps in a new index; the old one keeps answering until the new one is ready."}
              </p>
            </div>
            <dl className="stats">
              <div>
                <dt>Documents</dt>
                <dd>{shownVersion?.documents ?? 0}</dd>
              </div>
              <div>
                <dt>Passages</dt>
                <dd>{(shownVersion?.chunks ?? 0).toLocaleString()}</dd>
              </div>
              <div>
                <dt>Embedding model</dt>
                <dd>{modelName(shownVersion?.embedding_model)}</dd>
              </div>
              <div>
                <dt>Indexed</dt>
                <dd>{ago(active?.activated_at ?? active?.created_at)}</dd>
              </div>
            </dl>
          </section>

          {building && (
            <section className="banner banner-blue">
              <p>
                <strong>A new version (v{building.number}) is being built.</strong> Upload the new
                documents below. Questions keep being answered from v{active?.number} until you
                activate the new version.
              </p>
              {!demo && (
                <div className="actions">
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={building.documents === 0}
                    onClick={() => void guard(() => api.activate(building.id))}
                  >
                    Activate v{building.number}
                  </button>
                  <button type="button" className="btn" onClick={() => setConfirm("discard")}>
                    Discard
                  </button>
                </div>
              )}
            </section>
          )}

          {confirm === "replace" && (
            <Confirm
              text="This starts a new, empty version. Your current documents keep answering questions until you activate the new one."
              action="Start replacement"
              onYes={() => void guard(() => api.startReplacement(kb.id))}
              onNo={() => setConfirm("")}
            />
          )}
          {confirm === "discard" && building && (
            <Confirm
              danger
              text={`Discard v${building.number} and everything uploaded into it?`}
              action="Discard"
              onYes={() => void guard(() => api.discard(building.id))}
              onNo={() => setConfirm("")}
            />
          )}

          {!demo && (
            <div
              className={`dropzone${dragging ? " dropzone-on" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                void uploadFiles(e.dataTransfer.files);
              }}
            >
              <button type="button" className="link big" onClick={() => input.current?.click()} disabled={uploading}>
                {uploading ? "Uploading…" : "Drop files here, or click to upload"}
              </button>
              <p className="muted small">
                PDF, DOCX, Markdown, TXT · up to {bytes(status?.limits.max_upload_bytes ?? 26214400)} each ·
                checked before indexing
              </p>
              <input
                ref={input}
                type="file"
                multiple
                hidden
                accept=".pdf,.docx,.md,.markdown,.txt"
                onChange={(e) => {
                  if (e.target.files) void uploadFiles(e.target.files);
                  e.target.value = "";
                }}
              />
            </div>
          )}

          {outcomes.length > 0 && (
            <ul className="outcomes" aria-label="Upload results">
              {outcomes.map((o, i) => (
                <li key={i}>
                  <strong>{o.name}</strong>{" "}
                  {o.error ? (
                    <Badge tone="red">{o.error}</Badge>
                  ) : o.result?.status === "INDEXED" ? (
                    <Badge tone="green">Indexed · {o.result.chunk_count} passages</Badge>
                  ) : o.result?.status === "DUPLICATE" ? (
                    <Badge tone="grey">Already in this version</Badge>
                  ) : (
                    <Badge tone="red">Rejected: {o.result?.reason ?? "not accepted"}</Badge>
                  )}
                </li>
              ))}
            </ul>
          )}

          <section className="card table-card">
            <table>
              <thead>
                <tr>
                  <th>Document</th>
                  <th>Type</th>
                  <th>Pages</th>
                  <th>Passages</th>
                  <th>Status</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {docs.length === 0 && (
                  <tr>
                    <td colSpan={6} className="muted">
                      No documents in this version yet.
                    </td>
                  </tr>
                )}
                {docs.map((d) => (
                  <tr key={d.id}>
                    <td>
                      <strong>{d.filename}</strong>
                      {d.warnings.length > 0 && <p className="muted small">{d.warnings.join(" · ")}</p>}
                    </td>
                    <td>{d.kind}</td>
                    <td>{d.page_count ?? "—"}</td>
                    <td>{d.status === "INDEXED" ? d.chunk_count : "—"}</td>
                    <td>
                      {d.status === "INDEXED" ? (
                        <Badge tone="green">Indexed</Badge>
                      ) : (
                        <Badge tone="red">Rejected{d.reject_reason ? `: ${d.reject_reason}` : ""}</Badge>
                      )}
                    </td>
                    <td className="right">
                      {!demo && (
                        <button
                          type="button"
                          className="link danger"
                          onClick={() => void guard(() => api.deleteDocument(d.id))}
                          aria-label={`Delete ${d.filename}`}
                        >
                          Delete
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>

          {!demo && (
            <section className="card danger-zone">
              <h2>Delete this knowledge base</h2>
              <p className="muted">Removes its documents, passages, saved answers and every version. This cannot be undone.</p>
              {confirm === "delete" ? (
                <div className="actions">
                  <button type="button" className="btn btn-danger" onClick={() => void guard(() => api.deleteKb(kb.id))}>
                    Yes, delete {kb.name}
                  </button>
                  <button type="button" className="btn" onClick={() => setConfirm("")}>
                    Cancel
                  </button>
                </div>
              ) : (
                <button type="button" className="btn btn-danger-outline" onClick={() => setConfirm("delete")}>
                  Delete knowledge base…
                </button>
              )}
            </section>
          )}
        </>
      )}
    </main>
  );
}

function Confirm(props: {
  text: string;
  action: string;
  danger?: boolean;
  onYes: () => void;
  onNo: () => void;
}) {
  return (
    <div className="banner banner-amber" role="alertdialog">
      <p>{props.text}</p>
      <div className="actions">
        <button type="button" className={`btn ${props.danger ? "btn-danger" : "btn-primary"}`} onClick={props.onYes}>
          {props.action}
        </button>
        <button type="button" className="btn" onClick={props.onNo}>
          Cancel
        </button>
      </div>
    </div>
  );
}
