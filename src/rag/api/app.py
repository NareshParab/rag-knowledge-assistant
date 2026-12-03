"""FastAPI application: knowledge-base management and document upload."""

import json
import sqlite3
import threading
from collections.abc import Iterator
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag import kb
from rag.config import Settings, get_settings
from rag.db import connect, migrate
from rag.embed import Embedder, make_embedder
from rag.errors import ConflictError, NotFoundError
from rag.ingest.pipeline import ingest_document
from rag.llm import ChatLLM, OpenAICompatibleLLM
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
    if llm is None and settings.llm_base_url and settings.llm_model:
        app.state.llm = OpenAICompatibleLLM(
            settings.llm_base_url, settings.llm_api_key.get_secret_value(), settings.llm_model
        )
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

    @app.middleware("http")
    async def security_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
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

    @app.delete("/api/documents/{document_id}", status_code=204)
    def delete_document(document_id: int, conn: Conn) -> None:
        kb.delete_document(conn, document_id)

    return app
