"""Endpoints the web interface relies on: status, source viewer, saved evaluations, CORS."""

from __future__ import annotations

import json

from rag.evaluation.answers import saved_result
from rag.llm import FakeLLM
from tests.test_api import _answer_client, _penalty_setup, make_kb, upload


def _client(tmp_path, embedder, **kw):
    return _answer_client(tmp_path, embedder, kw.pop("llm", FakeLLM([])), **kw)


def test_status_describes_the_installation_without_secrets(tmp_path, embedder):
    c = _client(tmp_path, embedder, llm_api_key="gsk_very_secret_key", api_token="tok_secret")
    body = c.get("/api/status", headers={"Authorization": "Bearer tok_secret"}).json()
    assert body["model_configured"] is True and body["auth_required"] is True
    assert body["demo_mode"] is False and body["limits"]["question_max_chars"] == 1000
    assert "secret" not in json.dumps(body)
    assert c.get("/api/status").status_code == 401


def test_a_passage_comes_with_its_source_and_neighbours(tmp_path, embedder):
    c = _client(tmp_path, embedder)
    kb_id = _penalty_setup(c)
    hit = c.post(f"/api/knowledge-bases/{kb_id}/search", json={"query": "penalty per week"}).json()[
        "hits"
    ][0]
    r = c.get(f"/api/chunks/{hit['chunk_id']}?context=1")
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == hit["text"] and body["filename"] == hit["filename"]
    assert all(x["ordinal"] < body["ordinal"] for x in body["before"])
    assert all(x["ordinal"] > body["ordinal"] for x in body["after"])
    assert len(body["before"]) <= 1 and len(body["after"]) <= 1
    assert (
        c.get(f"/api/chunks/{hit['chunk_id']}?context=99").status_code == 200
    )  # capped, not an error
    assert c.get("/api/chunks/999999").status_code == 404


def test_saved_evaluations_are_listed_and_readable(tmp_path, embedder):
    results = tmp_path / "results"
    results.mkdir()
    (results / "run-a.json").write_text(
        json.dumps({"meta": {"created": "2026-01-01T00:00:00Z"}, "summary": {"questions": 3}})
    )
    (results / "run-b.json").write_text(
        json.dumps({"meta": {"created": "2026-02-01T00:00:00Z"}, "summary": {"questions": 5}})
    )
    (results / "broken.json").write_text("{not json")
    c = _client(tmp_path, embedder, results_dir=results)
    listed = c.get("/api/evaluations").json()
    assert [r["name"] for r in listed] == ["run-b", "run-a"]  # newest first, broken one skipped
    assert c.get("/api/evaluations/run-a").json()["summary"]["questions"] == 3
    for bad in ("nope", "..%2F..%2Fetc%2Fpasswd", ".hidden", "a%00b"):
        assert c.get(f"/api/evaluations/{bad}").status_code in (404, 422), bad
    assert (
        _client(tmp_path, embedder, results_dir=tmp_path / "missing").get("/api/evaluations").json()
        == []
    )


def test_the_committed_results_are_valid():
    from pathlib import Path

    files = sorted((Path(__file__).parent.parent / "eval" / "results").glob("*.json"))
    assert len(files) >= 5
    for f in files:
        data = json.loads(f.read_text())
        assert {"meta", "summary", "by_type", "wrong"} <= data.keys()
        assert 0 <= data["summary"]["status_accuracy"] <= 1


def test_saved_results_hold_no_question_or_model_text():
    rows = [
        {"id": "D1", "type": "x", "expected": "ANSWERED", "actual": "NOT_FOUND",
         "status_match": False,
         "detail": "verifier removed 1: low_overlap | [low_overlap] claim: 'SECRET CLAIM' quote: 'SECRET QUOTE'"},
        {"id": "D2", "type": "x", "expected": "ANSWERED", "actual": "ANSWERED",
         "status_match": True, "detail": ""},
    ]  # fmt: skip
    out = saved_result({"rows": rows, "summary": {}, "by_type": {}}, {"model": "m"})
    assert [w["id"] for w in out["wrong"]] == ["D1"]
    assert "SECRET" not in json.dumps(out)


def test_cors_allows_only_the_named_origins(tmp_path, embedder):
    c = _client(tmp_path, embedder, cors_origins="http://localhost:5173, *")
    ok = c.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert ok.headers["access-control-allow-origin"] == "http://localhost:5173"
    other = c.get("/api/health", headers={"Origin": "http://evil.test"})
    assert "access-control-allow-origin" not in other.headers
    # "*" in the setting is ignored: the API can change data, so no blanket permission
    star = _client(tmp_path / "x", embedder, cors_origins="*")
    assert (
        "access-control-allow-origin"
        not in star.get("/api/health", headers={"Origin": "http://evil.test"}).headers
    )


def test_the_browser_preflight_works_even_when_a_token_is_required(tmp_path, embedder):
    c = _client(tmp_path, embedder, cors_origins="http://localhost:5173", api_token="tok")
    r = c.options(
        "/api/knowledge-bases",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization",
        },
    )
    assert (
        r.status_code == 200
        and "authorization" in r.headers["access-control-allow-headers"].lower()
    )
    assert (
        c.get("/api/knowledge-bases", headers={"Origin": "http://localhost:5173"}).status_code
        == 401
    )


def test_no_cors_headers_by_default(tmp_path, embedder):
    c = _client(tmp_path, embedder)
    h = c.get("/api/health", headers={"Origin": "http://localhost:5173"}).headers
    assert "access-control-allow-origin" not in h


def test_upload_then_view_the_passage(tmp_path, embedder):
    c = _client(tmp_path, embedder)
    kb_id = make_kb(c)
    upload(c, kb_id, "a.md", b"# Fees\n\nThe filing fee is ten euro for every application.\n")
    hit = c.post(f"/api/knowledge-bases/{kb_id}/search", json={"query": "filing fee"}).json()[
        "hits"
    ][0]
    assert "ten euro" in c.get(f"/api/chunks/{hit['chunk_id']}").json()["text"]


# --------------------------------------------------------------- the web interface


def _built(tmp_path):
    web = tmp_path / "web"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><title>UI</title><div id=root></div>")
    (web / "assets" / "app.js").write_text("console.log(1)")
    return web


def test_the_built_interface_is_served_with_a_strict_policy(tmp_path, embedder):
    c = _client(tmp_path, embedder, web_dir=_built(tmp_path))
    page = c.get("/")
    assert page.status_code == 200 and "<title>UI</title>" in page.text
    csp = page.headers["content-security-policy"]
    assert (
        "script-src 'self'" in csp
        and "'unsafe-inline'" not in csp
        and "frame-ancestors 'none'" in csp
    )
    assert c.get("/assets/app.js").status_code == 200
    assert c.get("/assets/missing.js").status_code == 404
    assert c.get("/assets/../index.html").status_code in (200, 404)  # never a file outside assets
    assert "default-src 'none'" in c.get("/api/health").headers["content-security-policy"]


def test_no_interface_files_means_no_page_but_the_api_still_works(tmp_path, embedder):
    c = _client(tmp_path, embedder, web_dir=tmp_path / "nothing")
    assert c.get("/").status_code == 404 and c.get("/api/health").status_code == 200


def test_the_page_loads_without_a_token_but_the_api_still_needs_one(tmp_path, embedder):
    c = _client(tmp_path, embedder, web_dir=_built(tmp_path), api_token="tok")
    assert c.get("/").status_code == 200 and c.get("/assets/app.js").status_code == 200
    assert c.get("/api/status").status_code == 401
    assert c.get("/api/status", headers={"Authorization": "Bearer tok"}).status_code == 200


def test_the_committed_build_exists_and_has_no_inline_script():
    import re
    from pathlib import Path

    html = (Path(__file__).parent.parent / "src" / "rag" / "web" / "index.html").read_text()
    assert 'id="root"' in html
    scripts = re.findall(r"<script\b[^>]*>", html)
    assert scripts and all("src=" in tag for tag in scripts)  # every script is a file, none inline
    assert not re.search(r"<script\b[^>]*>(?!\s*</script>)", html)  # and none has a body
