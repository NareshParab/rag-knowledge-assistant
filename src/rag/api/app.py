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
from rag.retrieve import search_kb


class KbCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=8, ge=1, le=30)
    mode: Literal["hybrid", "keyword", "vector"] = "hybrid"


def create_app(settings: Settings | None = None, embedder: Embedder | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="RAG Knowledge Assistant",
        version="0.1.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.state.embedder = embedder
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

    Conn = Annotated[sqlite3.Connection, Depends(get_conn)]
    Emb = Annotated[Embedder, Depends(get_embedder)]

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
        return {"version_id": version_id, **result.__dict__}

    @app.post("/api/knowledge-bases/{kb_id}/search")
    def search(kb_id: int, body: SearchRequest, conn: Conn, emb: Emb) -> dict:
        result = search_kb(conn, kb_id, emb, body.query, mode=body.mode, top_k=body.top_k)
        return {"hits": [h.to_dict() for h in result.hits], "trace": result.trace}

    @app.delete("/api/documents/{document_id}", status_code=204)
    def delete_document(document_id: int, conn: Conn) -> None:
        kb.delete_document(conn, document_id)

    return app
