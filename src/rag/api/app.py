"""FastAPI application: knowledge-base management and document upload."""

import hmac
import json
import sqlite3
import threading
from collections.abc import Iterator
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag import kb
from rag.answer import answer_events
from rag.config import Settings, get_settings
from rag.db import connect, migrate
from rag.embed import Embedder, make_embedder
from rag.errors import ConflictError, NotFoundError
from rag.ingest.pipeline import ingest_document
from rag.llm import ChatLLM, FallbackLLM, OpenAICompatibleLLM
from rag.pacer import TokenPacer
from rag.ratelimit import SlidingWindowLimiter
from rag.rerank import Reranker, make_reranker
from rag.retrieve import search_kb
from rag.rewrite import Turn, condense_question


class KbCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=8, ge=1, le=30)
    mode: Literal["hybrid", "keyword", "vector"] = "hybrid"
    rerank: bool = True
    expand: bool = True
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)


class GlossaryBody(BaseModel):
    entries: dict[str, str] = Field(max_length=500)


def build_llm(settings: Settings) -> ChatLLM | None:
    """The configured model (with a pacer and optional fallback), or None if not configured."""
    if not (settings.llm_base_url and settings.llm_model):
        return None
    pacer = TokenPacer(settings.llm_tokens_per_minute) if settings.llm_tokens_per_minute else None
    extra = (
        {"reasoning_effort": settings.llm_reasoning_effort} if settings.llm_reasoning_effort else {}
    )
    primary = OpenAICompatibleLLM(
        settings.llm_base_url,
        settings.llm_api_key.get_secret_value(),
        settings.llm_model,
        pacer=pacer,
        extra_payload=extra,
    )
    if settings.llm_fallback_base_url and settings.llm_fallback_model:
        secondary = OpenAICompatibleLLM(
            settings.llm_fallback_base_url,
            settings.llm_fallback_api_key.get_secret_value(),
            settings.llm_fallback_model,
        )
        return FallbackLLM(primary, secondary)
    return primary


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)


class GateBody(BaseModel):
    rerank: float | None = None
    vector: float | None = None


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    llm: ChatLLM | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="RAG Knowledge Assistant",
        version="0.1.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.state.embedder = embedder
    app.state.reranker = reranker
    app.state.reranker_loaded = reranker is not None
    app.state.llm = llm
    if llm is None:
        app.state.llm = build_llm(settings)
    limiter = SlidingWindowLimiter(settings.ask_per_minute)
    app.state.embedder_lock = threading.Lock()

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    bootstrap = connect(settings.db_path)
    migrate(bootstrap)
    bootstrap.close()

    def get_conn() -> Iterator[sqlite3.Connection]:
        conn = connect(settings.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def get_embedder() -> Embedder:
        with app.state.embedder_lock:  # load the model once, on first use
            if app.state.embedder is None:
                app.state.embedder = make_embedder(
                    settings.embedder, settings.embedding_model, settings.models_dir
                )
            return app.state.embedder

    def get_reranker() -> Reranker | None:
        with app.state.embedder_lock:
            if not app.state.reranker_loaded:
                app.state.reranker = make_reranker(
                    settings.reranker, settings.rerank_model, settings.models_dir
                )
                app.state.reranker_loaded = True
            return app.state.reranker

    Conn = Annotated[sqlite3.Connection, Depends(get_conn)]
    Emb = Annotated[Embedder, Depends(get_embedder)]
    Rer = Annotated[Reranker | None, Depends(get_reranker)]

    read_only_ok = ("/ask", "/ask/stream", "/search")
    upload_overhead = 1024 * 1024  # multipart framing around the file
    token = settings.api_token.get_secret_value()

    def _refuse(status: int, detail: str, headers: dict[str, str] | None = None) -> JSONResponse:
        return JSONResponse({"detail": detail}, status_code=status, headers=headers)

    def _early_refusal(request: Request) -> JSONResponse | None:
        """Cheap checks that run before any route code or body parsing."""
        path, method = request.url.path, request.method
        if token and path != "/api/health":
            sent = request.headers.get("authorization", "")
            scheme, _, value = sent.partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(
                value.strip().encode(), token.encode()
            ):
                return _refuse(401, "Authentication required.", {"WWW-Authenticate": "Bearer"})
        if method in ("POST", "PUT", "PATCH", "DELETE"):
            if settings.demo_mode and not path.endswith(read_only_ok):
                return _refuse(403, "This is a read-only demo.")
            if "chunked" in request.headers.get("transfer-encoding", "").lower():
                return _refuse(411, "A Content-Length is required.")
            is_upload = path.endswith("/documents")
            limit = (
                settings.max_upload_bytes + upload_overhead
                if is_upload
                else settings.max_json_bytes
            )
            try:
                length = int(request.headers.get("content-length", "0") or 0)
            except ValueError:
                return _refuse(400, "Invalid Content-Length.")
            if length > limit:
                return _refuse(413, "The request is too large.")
        return None

    @app.middleware("http")
    async def guard_and_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = _early_refusal(request) or await call_next(request)
        h = response.headers
        h.setdefault("X-Content-Type-Options", "nosniff")
        h.setdefault("X-Frame-Options", "DENY")
        h.setdefault("Referrer-Policy", "no-referrer")
        h.setdefault("Cache-Control", "no-store")
        h.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        h.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if not request.url.path.startswith("/api/docs"):  # the docs page loads its own scripts
            h.setdefault("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
        return response

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(ConflictError)
    async def _conflict(_: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/knowledge-bases")
    def list_kbs(conn: Conn) -> list[dict]:
        return kb.list_kbs(conn)

    @app.post("/api/knowledge-bases", status_code=201)
    def create_kb(body: KbCreate, conn: Conn, emb: Emb) -> dict:
        kb_id = kb.create_kb(conn, body.name, body.description, emb)
        return kb.get_kb(conn, kb_id)

    @app.get("/api/knowledge-bases/{kb_id}")
    def get_kb(kb_id: int, conn: Conn) -> dict:
        return kb.get_kb(conn, kb_id)

    @app.delete("/api/knowledge-bases/{kb_id}", status_code=204)
    def delete_kb(kb_id: int, conn: Conn) -> None:
        kb.delete_kb(conn, kb_id, settings.files_dir)

    @app.post("/api/knowledge-bases/{kb_id}/versions", status_code=201)
    def start_replacement(kb_id: int, conn: Conn, emb: Emb) -> dict:
        kb.start_replacement(conn, kb_id, emb)
        return kb.get_kb(conn, kb_id)

    @app.post("/api/versions/{version_id}/activate")
    def activate(version_id: int, conn: Conn) -> dict:
        kb.activate_version(conn, version_id)
        row = conn.execute("SELECT kb_id FROM kb_versions WHERE id = ?", (version_id,)).fetchone()
        return kb.get_kb(conn, row["kb_id"])

    @app.delete("/api/versions/{version_id}", status_code=204)
    def discard(version_id: int, conn: Conn) -> None:
        kb.discard_version(conn, version_id, settings.files_dir)

    @app.get("/api/knowledge-bases/{kb_id}/documents")
    def documents(kb_id: int, conn: Conn, version_id: int | None = None) -> list[dict]:
        vid = version_id if version_id is not None else kb.target_version(conn, kb_id)
        out = kb.list_documents(conn, vid)
        for d in out:
            d["warnings"] = json.loads(d.pop("warnings_json") or "[]")
            d.pop("stored_path", None)
        return out

    @app.post("/api/knowledge-bases/{kb_id}/documents", status_code=201)
    async def upload(kb_id: int, conn: Conn, emb: Emb, file: Annotated[UploadFile, File()]) -> dict:
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            return JSONResponse({"detail": "The file is too large."}, status_code=413)  # type: ignore[return-value]
        version_id = kb.target_version(conn, kb_id)
        count = conn.execute(
            "SELECT COUNT(*) FROM documents WHERE version_id = ?", (version_id,)
        ).fetchone()[0]
        if count >= settings.max_documents_per_version:
            return JSONResponse(  # type: ignore[return-value]
                {"detail": f"This knowledge base already has {count} documents, the maximum."},
                status_code=409,
            )
        result = ingest_document(conn, version_id, file.filename, data, emb, settings)
        if result.status == "INDEXED" and version_id == kb.active_version(conn, kb_id)["id"]:
            kb.refresh_auto_glossary(conn, kb_id)
        return {"version_id": version_id, **result.__dict__}

    @app.post("/api/knowledge-bases/{kb_id}/search")
    def search(kb_id: int, body: SearchRequest, conn: Conn, emb: Emb, rer: Rer) -> dict:
        query, condense = condense_question(
            app.state.llm, [Turn(t.role, t.content) for t in body.history], body.query
        )
        result = search_kb(
            conn,
            kb_id,
            emb,
            query,
            mode=body.mode,
            top_k=body.top_k,
            expand=body.expand,
            reranker=rer if body.rerank else None,
            rerank_depth=settings.rerank_depth,
        )
        result.trace["condense"] = condense
        return {"hits": [h.to_dict() for h in result.hits], "trace": result.trace}

    @app.get("/api/knowledge-bases/{kb_id}/glossary")
    def get_glossary(kb_id: int, conn: Conn) -> dict:
        kb.get_kb(conn, kb_id)
        return kb.get_glossary_parts(conn, kb_id)

    @app.put("/api/knowledge-bases/{kb_id}/glossary")
    def put_glossary(kb_id: int, body: GlossaryBody, conn: Conn) -> dict:
        kb.get_kb(conn, kb_id)
        kb.set_manual_glossary(conn, kb_id, body.entries)
        return kb.get_glossary_parts(conn, kb_id)

    @app.post("/api/knowledge-bases/{kb_id}/glossary/refresh")
    def refresh_glossary(kb_id: int, conn: Conn) -> dict:
        kb.get_kb(conn, kb_id)
        kb.refresh_auto_glossary(conn, kb_id)
        return kb.get_glossary_parts(conn, kb_id)

    def _limit(request: Request) -> None:
        ok, retry = limiter.check(request.client.host if request.client else "unknown")
        if not ok:
            raise HTTPException(
                429, "Too many questions. Please wait a moment.", {"Retry-After": str(retry)}
            )

    @app.post("/api/knowledge-bases/{kb_id}/ask")
    def ask(
        kb_id: int,
        body: AskRequest,
        request: Request,
        conn: Conn,
        emb: Emb,
        rer: Rer,
    ) -> dict:
        _limit(request)
        events = answer_events(
            conn, kb_id, emb, rer, app.state.llm, body.question, settings,
            [Turn(t.role, t.content) for t in body.history],
        )  # fmt: skip
        final = None
        for kind, payload in events:
            if kind == "answer":
                final = payload
        return final.to_dict()  # type: ignore[union-attr]

    @app.post("/api/knowledge-bases/{kb_id}/ask/stream")
    def ask_stream(
        kb_id: int, body: AskRequest, request: Request, emb: Emb, rer: Rer
    ) -> StreamingResponse:
        """Server-sent events: progress stages while it works, then the verified answer.

        Answers are verified against the sources before they are shown, so tokens are not
        streamed as the model writes them; the stages keep the interface responsive instead.
        """
        _limit(request)
        # Fail on an unknown knowledge base with a normal 404, before streaming starts.
        probe = connect(settings.db_path)
        try:
            kb.get_kb(probe, kb_id)
        finally:
            probe.close()

        def sse(event: str, data: object) -> str:
            return f"event: {event}\ndata: {json.dumps(data)}\n\n"

        def generate() -> Iterator[str]:
            conn = connect(settings.db_path)  # own connection: this runs after the request ends
            try:
                events = answer_events(
                    conn, kb_id, emb, rer, app.state.llm, body.question, settings,
                    [Turn(t.role, t.content) for t in body.history],
                )  # fmt: skip
                for kind, payload in events:
                    yield sse(kind, payload.to_dict() if kind == "answer" else payload)  # type: ignore[union-attr]
                yield sse("done", {})
            except Exception:
                yield sse("error", {"detail": "The answer could not be produced."})
            finally:
                conn.close()

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/knowledge-bases/{kb_id}/gate")
    def get_gate(kb_id: int, conn: Conn) -> dict:
        kb.get_kb(conn, kb_id)
        return {
            "calibrated": kb.get_gate_thresholds(conn, kb_id),
            "defaults": {
                "rerank": settings.gate_rerank_threshold,
                "vector": settings.gate_vector_threshold,
            },
        }

    @app.put("/api/knowledge-bases/{kb_id}/gate")
    def put_gate(kb_id: int, body: GateBody, conn: Conn) -> dict:
        kb.get_kb(conn, kb_id)
        kb.set_gate_thresholds(conn, kb_id, body.model_dump(exclude_none=True))
        return {"calibrated": kb.get_gate_thresholds(conn, kb_id)}

    @app.delete("/api/documents/{document_id}", status_code=204)
    def delete_document(document_id: int, conn: Conn) -> None:
        kb.delete_document(conn, document_id)

    return app
