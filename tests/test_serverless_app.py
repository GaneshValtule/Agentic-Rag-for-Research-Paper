"""Serverless mode end to end: activate() rebinding, the real agent over the bundle + DynamoDB (moto),
and the Lambda app's origin check, admin gate, quota and health - with Postgres and Qdrant made
unusable so any stray call fails the test."""

from __future__ import annotations

import json
import sys

import httpx
import pytest

moto = pytest.importorskip("moto")
pytest.importorskip("fastapi")

from paperqa import llm  # noqa: E402
from paperqa.agent import prompts as P  # noqa: E402
from paperqa.serverless import bundle as B  # noqa: E402
from paperqa.serverless import retrieval as R  # noqa: E402
from paperqa.serverless import testing as T  # noqa: E402

STEP_OF = {P.ROUTE_SYSTEM: "route", P.GRADE_SYSTEM: "grade", P.REWRITE_SYSTEM: "rewrite",
           P.WRITE_SYSTEM: "write", P.CHECK_SYSTEM: "check"}


def J(**kw) -> str:
    return json.dumps(kw)


class FakeLLM:
    def __init__(self, **script):
        self.script = script
        self.calls = []

    def __call__(self, prompt, *, system="", tier="small", max_tokens=1024, json_mode=False):
        step = STEP_OF[system]
        self.calls.append(step)
        return llm.LLMResult(text=self.script[step], model="fake", input_tokens=10, output_tokens=5,
                             latency_s=0.01, cost_usd=0.0)


ROUTE_PAPERS = J(route="papers", sub_questions=[], year_from=None, year_to=None, authors=[], categories=[],
                 keywords=[])
PAPERS_LLM = dict(route=ROUTE_PAPERS, grade=J(relevant=[1, 2, 3], missing=""),
                  write="The learning rate is 2e-4 [1].", check=J(claims=[{"id": 1, "supported": True}]))


@pytest.fixture
def served(tmp_path, monkeypatch):
    """Serverless backend on a synthetic bundle + moto DynamoDB; Postgres/Qdrant booby-trapped."""
    from paperqa import serverless
    from paperqa.serverless import storage

    stray: list[str] = []

    # --- any Postgres / Qdrant use is recorded and fails
    import psycopg

    def no_pg(*a, **k):
        stray.append("psycopg.connect")
        raise AssertionError("psycopg.connect called in serverless mode")

    monkeypatch.setattr(psycopg, "connect", no_pg)
    try:
        import qdrant_client

        def no_qdrant(self, *a, **k):
            stray.append("QdrantClient")
            raise AssertionError("QdrantClient created in serverless mode")

        monkeypatch.setattr(qdrant_client.QdrantClient, "__init__", no_qdrant)
    except ImportError:
        pass
    for name in ("qdrant_client", "qdrant_client.models"):  # new imports fail outright
        monkeypatch.setitem(sys.modules, name, None)

    bdir = T.make_bundle(tmp_path / "bundle")
    monkeypatch.setenv("INDEX_DIR", str(bdir))
    monkeypatch.setattr(R, "_model", T.fake_model)
    for k, v in {"AWS_DEFAULT_REGION": "us-east-1", "AWS_ACCESS_KEY_ID": "t", "AWS_SECRET_ACCESS_KEY": "t",
                 "DDB_TABLE": "paperqa-app-test", "DAILY_QUESTION_QUOTA": "300"}.items():
        monkeypatch.setenv(k, v)
    for k in ("ORIGIN_VERIFY_SECRET", "ADMIN_TOKEN", "DYNAMODB_ENDPOINT_URL"):
        monkeypatch.delenv(k, raising=False)
    B.reset()
    with moto.mock_aws():
        storage.reset()
        storage.create_table()
        serverless.activate(force=True)
        try:
            yield stray
        finally:
            serverless.deactivate()
            storage.reset()
            B.reset()


def test_activate_rebinds_and_deactivate_restores(served):
    import paperqa.retrieval.search as search
    import paperqa.tools.metadata as metadata
    import paperqa.tools.web as web
    from paperqa import serverless, tracing

    assert search.Retriever is R.EmbeddedRetriever and search.Filters is R.Filters
    assert web.search.__module__ == "paperqa.serverless.web"
    assert metadata.query_papers.__module__ == "paperqa.serverless.metadata"
    assert tracing.save.__module__ == "paperqa.serverless.storage"
    serverless.deactivate()
    assert not serverless.is_active()
    assert tracing.save.__module__ == "paperqa.tracing"
    assert sys.modules.get("paperqa.retrieval.search") is not R
    serverless.activate(force=True)  # fixture teardown deactivates again


def test_agent_runs_without_postgres_or_qdrant(served, monkeypatch):
    from paperqa.agent import run
    from paperqa.contracts import AgentConfig
    from paperqa.serverless import storage

    fake = FakeLLM(**PAPERS_LLM)
    monkeypatch.setattr(llm, "complete", fake)
    r = run("What learning rate does LoRA training use?", AgentConfig())
    assert not r.abstained and r.route == "papers", r.path
    assert r.citations[0].arxiv_id == "2401.00001" and r.citations[0].source == "paper"
    assert storage.get_trace(r.trace_id)["answer"] == r.answer  # trace in DynamoDB
    again = run("what learning rate does LoRA training use", AgentConfig())  # answer cache in DynamoDB
    assert again.cached and again.path[0] == "cache:hit"
    assert served == []


def test_agent_metadata_route_uses_sqlite(served, monkeypatch):
    from paperqa.agent import run
    from paperqa.contracts import AgentConfig

    monkeypatch.setattr(llm, "complete", FakeLLM(
        route=J(route="metadata", sub_questions=[], year_from=2024, year_to=2025, authors=[], categories=[],
                keywords=[]),
        write="Two papers [1] [2].", check=J(claims=[{"id": 1, "supported": True}])))
    r = run("Which papers in the collection were published from 2024 to 2025?", AgentConfig(use_cache=False))
    assert r.route == "metadata" and {c.arxiv_id for c in r.citations} <= {"2401.00001", "2501.00003"}
    assert served == []


def test_agent_web_route_uses_public_apis(served, monkeypatch):
    from paperqa.agent import run
    from paperqa.contracts import AgentConfig
    from paperqa.serverless import web

    def handler(req):
        if "rest.php" in str(req.url):
            return httpx.Response(200, json={"pages": [{"key": "Tungsten", "title": "Tungsten",
                                                        "excerpt": "Tungsten boils at 5555 C."}]})
        return httpx.Response(503)

    monkeypatch.setattr(web, "_http_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(llm, "complete", FakeLLM(route=J(route="out_of_scope", sub_questions=[]),
                                                 write="Tungsten boils at 5555 C [1].",
                                                 check=J(claims=[{"id": 1, "supported": True}])))
    r = run("What is the boiling point of tungsten?", AgentConfig(use_cache=False))
    assert r.used_web and r.citations[0].url == "https://en.wikipedia.org/wiki/Tungsten"
    assert served == []


# ----------------------------------------------------------------------------- Lambda app


@pytest.fixture
def client(served, monkeypatch):
    from fastapi.testclient import TestClient

    from paperqa.api import health
    from paperqa.serverless import lambda_app

    def ollama(req):
        return httpx.Response(200, json={"models": [{"name": "gemma4:latest"}]})

    from paperqa.serverless import health as shealth

    monkeypatch.setattr(health, "transport", httpx.MockTransport(ollama))
    monkeypatch.setattr(llm, "complete", FakeLLM(**PAPERS_LLM))
    from paperqa.serverless import deadline

    shealth.reset()
    with TestClient(lambda_app.app) as c:
        yield c
    shealth.reset()
    deadline._deadline = deadline._owner = None


def _events(resp):
    return [json.loads(ln) for ln in resp.text.splitlines() if ln.strip()]


def test_health_is_fast_minimal_and_never_loads_the_bundle(client, served):
    import asyncio

    from paperqa.serverless import health as shealth

    r = client.get("/health")
    assert r.status_code == 200, r.text
    assert set(r.json()) == {"status", "bundle_loaded", "index_version", "llm_ok", "storage_ok"}
    assert r.json()["bundle_loaded"] is False and B.loaded() is None  # readiness probe: no bundle load
    assert r.json()["status"] in ("starting", "ok")
    asyncio.run(shealth.refresh())  # the background check, run here deterministically
    client.get("/papers")  # a real request loads the bundle
    r = client.get("/health")
    assert r.json() == {"status": "ok", "bundle_loaded": True, "index_version": "3:2501.00003:4",
                        "llm_ok": True, "storage_ok": True}
    assert "http" not in r.text and served == []


def test_health_degraded_is_still_200_and_hides_details(client, monkeypatch):
    import asyncio

    from paperqa.api import health
    from paperqa.serverless import health as shealth

    def down(req):
        raise httpx.ConnectError("connection refused to https://private-llm.internal:11434")

    monkeypatch.setattr(health, "transport", httpx.MockTransport(down))
    asyncio.run(shealth.refresh())
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "degraded" and r.json()["llm_ok"] is False
    assert "private" not in r.text


def test_heartbeat_lines_while_the_agent_is_silent(client, monkeypatch):
    import time as _time

    monkeypatch.setenv("HEARTBEAT_S", "0.2")
    fake = FakeLLM(**PAPERS_LLM)

    def slow(prompt, **kw):
        if not fake.calls:
            _time.sleep(0.7)
        return fake(prompt, **kw)

    monkeypatch.setattr(llm, "complete", __import__("paperqa.serverless.deadline", fromlist=["x"]).wrap_complete(slow))
    ev = _events(client.post("/ask", json={"question": "What learning rate does LoRA training use?"}))
    assert any(e["type"] == "heartbeat" for e in ev)
    assert ev[-1]["type"] == "result"


def test_soft_deadline_abstains_gracefully(client, monkeypatch):
    import time as _time

    from paperqa.serverless import deadline

    monkeypatch.setenv("ASK_SOFT_DEADLINE_S", "0.5")
    fake = FakeLLM(**PAPERS_LLM)

    def slow(prompt, **kw):
        _time.sleep(0.3)
        return fake(prompt, **kw)

    monkeypatch.setattr(llm, "complete", deadline.wrap_complete(slow))
    t0 = _time.monotonic()
    ev = _events(client.post("/ask", json={"question": "What learning rate does LoRA training use?"}))
    assert ev[-1]["type"] == "result" and ev[-1]["result"]["abstained"] is True
    assert _time.monotonic() - t0 < 5 and len(fake.calls) < 4
    assert deadline.remaining() is None  # cleared after the request


def test_hard_deadline_closes_the_stream(client, monkeypatch):
    import time as _time

    monkeypatch.setenv("ASK_HARD_DEADLINE_S", "0.5")
    monkeypatch.setenv("HEARTBEAT_S", "0.2")
    fake = FakeLLM(**PAPERS_LLM)

    def hang_once(prompt, **kw):
        if not fake.calls:
            _time.sleep(1.5)
        return fake(prompt, **kw)

    monkeypatch.setattr(llm, "complete", hang_once)
    ev = _events(client.post("/ask", json={"question": "What learning rate does LoRA training use?"}))
    assert ev[-1]["type"] == "error" and "too long" in ev[-1]["message"]
    assert not any(e["type"] == "result" for e in ev)
    from paperqa.serverless import deadline

    left = deadline.remaining()  # budget stays exhausted for the orphaned agent thread
    assert left is not None and left <= 0


def test_ask_streams_and_papers_from_sqlite(client, served):
    r = client.post("/ask", json={"question": "What learning rate does LoRA training use?"})
    assert r.status_code == 200
    ev = _events(r)
    assert ev[-1]["type"] == "result" and ev[-1]["result"]["citations"][0]["arxiv_id"] == "2401.00001"
    p = client.get("/papers", params={"q": "qlora"}).json()
    assert p["total"] == 1 and p["items"][0]["arxiv_id"] == "2305.14314"
    tid = ev[-1]["result"]["trace_id"]
    fb = client.post("/feedback", json={"trace_id": tid, "rating": "up"})
    assert fb.status_code == 201 and fb.json()["id"] == 1
    assert client.post("/feedback", json={"trace_id": tid, "rating": "up"}).json()["id"] == 1  # idempotent
    r = client.post("/feedback", json={"trace_id": tid, "rating": "down"})
    assert r.status_code == 409 and "already" in r.json()["detail"]
    assert client.post("/feedback", json={"trace_id": tid, "rating": "up", "comment": "x" * 501}).status_code == 422
    assert client.post("/feedback", json={"trace_id": "unknown", "rating": "up"}).status_code == 404
    assert served == []


def test_quota_returns_friendly_429(client, monkeypatch):
    from paperqa.serverless import storage

    monkeypatch.setenv("DAILY_QUESTION_QUOTA", "1")
    assert client.post("/ask", json={"question": "   "}).status_code == 422  # invalid: no quota used
    for bad in ({"question": "x" * 1001}, {"question": "ok?", "check_answer": "maybe"}, {"q": "ok?"}, ["ok?"]):
        assert client.post("/ask", json=bad).status_code == 422, bad  # full AskBody validation, no quota
    assert client.post("/ask", content=b"{not json", headers={"Content-Type": "application/json"}).status_code == 422
    assert storage.quota_used() == 0
    assert client.post("/ask", json={"question": "What learning rate?"}).status_code == 200
    r = client.post("/ask", json={"question": "Another question?"})
    assert r.status_code == 429 and "limit" in r.json()["detail"] and int(r.headers["retry-after"]) > 0


def test_ask_requires_json_content_type_before_quota(client, monkeypatch):
    from paperqa.serverless import storage

    monkeypatch.setenv("DAILY_QUESTION_QUOTA", "5")
    body = json.dumps({"question": "What learning rate?"}).encode()
    # what a cross-site <form enctype="text/plain"> (or urlencoded / multipart) can send
    for ctype in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", None):
        headers = {"Content-Type": ctype} if ctype else {}
        r = client.post("/ask", content=body, headers=headers)
        assert r.status_code == 415, ctype
    assert storage.quota_used() == 0
    r = client.post("/ask", content=body, headers={"Content-Type": "application/json; charset=utf-8"})
    assert r.status_code == 200 and storage.quota_used() == 1


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_quota_zero_pauses_the_demo(client, monkeypatch, limit):
    monkeypatch.setenv("DAILY_QUESTION_QUOTA", limit)
    r = client.post("/ask", json={"question": "What learning rate?"})
    assert r.status_code == 429 and "paused" in r.json()["detail"] and r.headers["retry-after"]
    assert client.post("/ask", json={"question": "   "}).status_code == 422  # validation still first


def test_cache_control_lets_cloudfront_cache_only_static_pages(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "admin-token-123")
    cc = lambda r: r.headers.get("cache-control")  # noqa: E731
    for path in ("/", "/dashboard", "/static/chat.js", "/static/app.css"):
        r = client.get(path)
        assert r.status_code == 200 and cc(r) == "public, max-age=300", path
    assert cc(client.get("/health")) == "public, max-age=30"
    assert cc(client.get("/static/missing.js")) == "no-store"  # errors are never cached
    ok = {"Authorization": "Bearer admin-token-123"}
    dynamic = [client.get("/papers"), client.get("/metrics"), client.get("/dashboard/data"),
               client.get("/dashboard/data", headers=ok), client.get("/feedback/export", headers=ok),
               client.get("/trace/abc", headers=ok),
               client.post("/feedback", json={"trace_id": "abc", "rating": "up"}),
               client.post("/ask", json={"question": "What learning rate?"}),
               client.post("/ask", content=b"x", headers={"Content-Type": "text/plain"})]
    for r in dynamic:
        assert cc(r) == "no-store", (r.request.url, r.status_code, cc(r))


def test_origin_verify_rejects_everything_without_secret(client, monkeypatch):
    monkeypatch.setenv("ORIGIN_VERIFY_SECRET", "s3cr3t-value")
    for method, path in (("get", "/health"), ("get", "/"), ("get", "/papers"), ("post", "/ask")):
        r = getattr(client, method)(path)
        assert r.status_code == 403, path
    assert client.get("/health", headers={"X-Origin-Verify": "wrong"}).status_code == 403
    assert client.get("/health", headers={"X-Origin-Verify": "s3cr3t-value"}).status_code == 200
    assert client.post("/ask", json={"question": "x?"}).status_code == 403
    assert B.loaded() is None  # rejected before any heavy work


def test_admin_endpoints_fail_closed(client, monkeypatch):
    admin = ["/trace/abc", "/dashboard/data", "/feedback/export", "/docs", "/redoc", "/openapi.json"]
    for path in admin:
        assert client.get(path).status_code == 404, path
    monkeypatch.setenv("ADMIN_TOKEN", "admin-token-123")
    for path in admin:
        assert client.get(path).status_code == 401, path
        assert client.get(path, headers={"Authorization": "Bearer nope"}).status_code == 401, path
    ok = {"Authorization": "Bearer admin-token-123"}
    assert client.get("/dashboard/data", headers=ok).status_code == 200
    assert client.get("/feedback/export", headers=ok).status_code == 200
    assert client.get("/openapi.json", headers=ok).status_code == 200
    assert client.get("/trace/abc", headers=ok).status_code == 404  # authorised, trace just missing
    # public endpoints stay public (the dashboard shell has no data; /dashboard/data is gated)
    assert client.get("/papers").status_code == 200
    assert client.get("/dashboard").status_code == 200
