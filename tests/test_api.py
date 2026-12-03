from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rag.api.app import create_app
from rag.config import Settings
from tests.helpers import make_encrypted_pdf
from tests.test_pipeline import CARBON, COOKING


@pytest.fixture
def client(tmp_path, embedder):
    settings = Settings(
        data_dir=tmp_path / "d", embedder="fake", max_upload_bytes=64 * 1024, _env_file=None
    )
    return TestClient(create_app(settings, embedder))


def upload(client, kb_id, name, data):
    return client.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": (name, data, "application/octet-stream")},
    )


def make_kb(client, name="Policy"):
    r = client.post("/api/knowledge-bases", json={"name": name, "description": "demo"})
    assert r.status_code == 201
    return r.json()["id"]


def test_health_and_security_headers(client):
    r = client.get("/api/health")
    assert r.json() == {"status": "ok"}
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["referrer-policy"] == "no-referrer"


def test_create_list_and_get_knowledge_base(client):
    kb_id = make_kb(client)
    assert [k["name"] for k in client.get("/api/knowledge-bases").json()] == ["Policy"]
    got = client.get(f"/api/knowledge-bases/{kb_id}").json()
    assert got["versions"][0]["status"] == "ACTIVE"


def test_duplicate_name_and_unknown_ids(client):
    make_kb(client)
    assert client.post("/api/knowledge-bases", json={"name": "Policy"}).status_code == 409
    assert client.post("/api/knowledge-bases", json={"name": ""}).status_code == 422
    assert client.get("/api/knowledge-bases/999").status_code == 404
    assert upload(client, 999, "a.md", b"# x\n\nbody text here").status_code == 404


def test_upload_list_and_delete_document(client):
    kb_id = make_kb(client)
    r = upload(client, kb_id, "carbon.md", CARBON)
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "INDEXED" and body["chunk_count"] >= 2

    docs = client.get(f"/api/knowledge-bases/{kb_id}/documents").json()
    assert [d["filename"] for d in docs] == ["carbon.md"]
    assert docs[0]["chunk_count"] == body["chunk_count"]
    assert "stored_path" not in docs[0]  # server paths never leave the server

    assert client.delete(f"/api/documents/{body['document_id']}").status_code == 204
    assert client.get(f"/api/knowledge-bases/{kb_id}/documents").json() == []
    assert client.delete(f"/api/documents/{body['document_id']}").status_code == 404


def test_rejections_are_reported_not_raised(client):
    kb_id = make_kb(client)
    bad = upload(client, kb_id, "evil.exe", b"MZ" * 50).json()
    assert bad["status"] == "REJECTED" and "Unsupported" in bad["reason"]
    locked = upload(client, kb_id, "locked.pdf", make_encrypted_pdf()).json()
    assert locked["status"] == "REJECTED"
    docs = client.get(f"/api/knowledge-bases/{kb_id}/documents").json()
    assert [(d["filename"], d["status"]) for d in docs] == [("locked.pdf", "REJECTED")]


def test_oversized_upload_is_refused_with_413(client):
    kb_id = make_kb(client)
    assert upload(client, kb_id, "big.txt", b"x" * (70 * 1024)).status_code == 413


def test_path_traversal_filename_is_neutralised(client):
    kb_id = make_kb(client)
    r = upload(client, kb_id, "../../../etc/evil.md", CARBON).json()
    assert r["filename"] == "evil.md"


def test_replace_the_knowledge_end_to_end(client):
    """Delete the old data, add the new data: the knowledge base switches over."""
    kb_id = make_kb(client)
    upload(client, kb_id, "carbon.md", CARBON)
    v1 = client.get(f"/api/knowledge-bases/{kb_id}").json()["active_version_id"]

    r = client.post(f"/api/knowledge-bases/{kb_id}/versions")
    assert r.status_code == 201
    assert client.post(f"/api/knowledge-bases/{kb_id}/versions").status_code == 409

    v2 = next(v["id"] for v in r.json()["versions"] if v["status"] == "BUILDING")
    up = upload(client, kb_id, "cooking.md", COOKING).json()
    assert up["version_id"] == v2

    # the old version is still active and serving while the new one builds
    assert client.get(f"/api/knowledge-bases/{kb_id}").json()["active_version_id"] == v1

    done = client.post(f"/api/versions/{v2}/activate")
    assert done.status_code == 200
    assert done.json()["active_version_id"] == v2
    names = [d["filename"] for d in client.get(f"/api/knowledge-bases/{kb_id}/documents").json()]
    assert names == ["cooking.md"]


def test_delete_knowledge_base(client):
    kb_id = make_kb(client)
    upload(client, kb_id, "carbon.md", CARBON)
    assert client.delete(f"/api/knowledge-bases/{kb_id}").status_code == 204
    assert client.get("/api/knowledge-bases").json() == []


def test_search_endpoint_returns_hits_and_a_trace(client):
    kb_id = make_kb(client)
    upload(client, kb_id, "carbon.md", CARBON)
    r = client.post(
        f"/api/knowledge-bases/{kb_id}/search",
        json={"query": "penalty per certificate", "top_k": 3},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["hits"] and "penalty" in body["hits"][0]["text"].lower()
    assert {"filename", "section_path", "page_start", "keyword_rank", "vector_rank"} <= set(
        body["hits"][0]
    )
    assert body["trace"]["mode"] == "hybrid" and "total_ms" in body["trace"]["timings_ms"]


def test_search_endpoint_validates_input(client):
    kb_id = make_kb(client)
    url = f"/api/knowledge-bases/{kb_id}/search"
    assert client.post(url, json={"query": ""}).status_code == 422
    assert client.post(url, json={"query": "x", "mode": "magic"}).status_code == 422
    assert client.post(url, json={"query": "x", "top_k": 0}).status_code == 422
    assert client.post(url, json={"query": "x", "top_k": 31}).status_code == 422
    assert client.post("/api/knowledge-bases/999/search", json={"query": "x"}).status_code == 404


def test_glossary_is_mined_on_upload_and_can_be_edited(client):
    kb_id = make_kb(client)
    doc = b"# Rules\n\n## Appeals\n\nThe Harbour Review Board (HRB) decides appeals within ninety days of receipt.\n"
    assert upload(client, kb_id, "r.md", doc).json()["status"] == "INDEXED"
    g = client.get(f"/api/knowledge-bases/{kb_id}/glossary").json()
    assert g == {"auto": {"HRB": "Harbour Review Board"}, "manual": {}}

    put = client.put(
        f"/api/knowledge-bases/{kb_id}/glossary", json={"entries": {"XYZ": "Something Extra"}}
    )
    assert put.status_code == 200 and put.json()["manual"] == {"XYZ": "Something Extra"}
    assert (
        client.put(
            f"/api/knowledge-bases/{kb_id}/glossary", json={"entries": {"bad key": "x"}}
        ).status_code
        == 409
    )
    assert client.post(f"/api/knowledge-bases/{kb_id}/glossary/refresh").json()["auto"] == {
        "HRB": "Harbour Review Board"
    }
    assert client.get("/api/knowledge-bases/999/glossary").status_code == 404


def test_search_applies_glossary_and_reranker_and_reports_them(tmp_path, embedder):
    from rag.rerank import FakeReranker

    settings = Settings(data_dir=tmp_path / "d", embedder="fake", _env_file=None)
    client = TestClient(create_app(settings, embedder, reranker=FakeReranker()))
    kb_id = make_kb(client)
    doc = (
        b"# Rules\n\n## Scope\n\nThese rules cover every vessel visiting the Northern Coast Authority harbours.\n\n"
        b"## Register\n\nThe Northern Coast Authority (NCA) keeps a public register of operators.\n"
    )
    upload(client, kb_id, "r.md", doc)
    r = client.post(
        f"/api/knowledge-bases/{kb_id}/search", json={"query": "which vessels do NCA rules cover"}
    ).json()
    assert r["trace"]["expansions"] == [{"matched": "NCA", "added": "Northern Coast Authority"}]
    assert r["trace"]["reranked"] is True and r["trace"]["rerank_model"] == "fake-overlap"
    assert r["hits"][0]["rerank_score"] is not None and r["hits"][0]["pre_rerank_rank"] is not None
    assert r["trace"]["condense"] == {"used": False, "reason": "no history"}

    off = client.post(
        f"/api/knowledge-bases/{kb_id}/search",
        json={"query": "which vessels do NCA rules cover", "rerank": False, "expand": False},
    ).json()
    assert off["trace"]["reranked"] is False and off["trace"]["expansions"] == []


def test_search_rewrites_follow_ups_when_a_model_is_configured(tmp_path, embedder):
    from rag.llm import FakeLLM

    llm = FakeLLM(["What is the penalty for late filing?"])
    settings = Settings(data_dir=tmp_path / "d", embedder="fake", reranker="none", _env_file=None)
    client = TestClient(create_app(settings, embedder, llm=llm))
    kb_id = make_kb(client)
    upload(client, kb_id, "carbon.md", CARBON)
    body = {
        "query": "and what is the penalty?",
        "history": [
            {"role": "user", "content": "Tell me about filing."},
            {"role": "assistant", "content": "Reports are due yearly."},
        ],
    }
    r = client.post(f"/api/knowledge-bases/{kb_id}/search", json=body).json()
    assert r["trace"]["condense"]["used"] is True
    assert r["trace"]["query"] == "What is the penalty for late filing?"
    assert len(llm.calls) == 1
    too_long = {"query": "x", "history": [{"role": "user", "content": "y"}] * 21}
    assert client.post(f"/api/knowledge-bases/{kb_id}/search", json=too_long).status_code == 422
