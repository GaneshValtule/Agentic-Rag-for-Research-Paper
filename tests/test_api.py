"""API tests with a fake agent; DB-backed tests skip when Postgres is not reachable."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import types
import uuid

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient

from paperqa import tracing
from paperqa.api import app as app_module
from paperqa.api import ask, feedback, health
from paperqa.config import get_settings
from paperqa.contracts import AgentConfig, AgentResult, Citation, StepRecord
from paperqa.eval.testset import load as load_testset


def fake_result(question: str, **kw) -> AgentResult:
    return AgentResult(
        question=question,
        answer="LoRA initializes B to zero [1] and A randomly [2].",
        citations=[
            Citation(n=1, source="paper", text="B is initialized to zero", chunk_id="c1", arxiv_id="2106.09685",
                     title="LoRA", section_path=["4 Method"], url="https://arxiv.org/abs/2106.09685"),
            Citation(n=2, source="web", text="A uses Gaussian init", url="https://example.org/lora"),
        ],
        abstained=False, route="papers", path=["route:papers", "retrieve", "grade:pass", "write", "check"],
        latency_s=1.5, n_llm_calls=4,
        steps=[StepRecord(name="write", started_at=0.0, duration_s=1.0, input_tokens=10, output_tokens=5)],
        **kw,
    )


def install_agent(monkeypatch, run) -> None:
    mod = types.ModuleType("paperqa.agent")
    mod.run = run
    monkeypatch.setitem(sys.modules, "paperqa.agent", mod)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "init_schemas", lambda: None)
    with TestClient(app_module.app) as c:
        yield c


def events(resp) -> list[dict]:
    return [json.loads(ln) for ln in resp.text.splitlines() if ln.strip()]


# ----------------------------------------------------------------------------- /ask

def test_ask_streams_steps_then_result(client, monkeypatch):
    seen = {}

    def run(question, config=None, on_event=None):
        seen["config"] = config
        for name in ("route", "retrieve", "grade", "write", "check"):
            on_event({"type": "step", "name": name, "status": "start", "detail": {}})
            on_event({"type": "step", "name": name, "status": "end", "detail": {"route": "papers"} if name == "route" else {}})
        res = fake_result(question)
        on_event({"type": "result", "result": res.to_dict()})
        return res

    install_agent(monkeypatch, run)
    r = client.post("/ask", json={"question": "  How is LoRA initialized?  ", "check_answer": False})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/x-ndjson")
    evs = events(r)
    assert [e["type"] for e in evs] == ["step"] * 10 + ["result"]
    assert evs[0] == {"type": "step", "name": "route", "status": "start", "detail": {}}
    res = evs[-1]["result"]
    assert res["question"] == "How is LoRA initialized?"
    assert res["citations"][0]["arxiv_id"] == "2106.09685" and res["path"][0] == "route:papers"
    assert isinstance(seen["config"], AgentConfig) and seen["config"].check_answer is False


def test_ask_result_sent_even_if_agent_does_not_emit_it(client, monkeypatch):
    install_agent(monkeypatch, lambda q, config=None, on_event=None: fake_result(q))
    evs = events(client.post("/ask", json={"question": "q"}))
    assert evs[-1]["type"] == "result" and evs[-1]["result"]["answer"].startswith("LoRA")


def test_ask_error_event(client, monkeypatch):
    def run(question, config=None, on_event=None):
        on_event({"type": "step", "name": "route", "status": "start", "detail": {}})
        raise RuntimeError("ollama timed out")

    install_agent(monkeypatch, run)
    r = client.post("/ask", json={"question": "q"})
    assert r.status_code == 200
    evs = events(r)
    assert evs[0]["type"] == "step"
    assert evs[-1] == {"type": "error", "message": "ollama timed out"}
    assert client.app.state.gate.active == 0 and not client.app.state.gate.sem.locked()


@pytest.mark.parametrize("q", ["x" * 1001, "", "   "])
def test_ask_rejects_bad_question(client, q):
    assert client.post("/ask", json={"question": q}).status_code == 422


def test_ask_429_when_queue_full(client, monkeypatch):
    install_agent(monkeypatch, lambda q, config=None, on_event=None: fake_result(q))
    client.app.state.gate = ask.Gate(concurrency=0, max_queue=0)  # busy GPU, no room to wait
    r = client.post("/ask", json={"question": "q"})
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_ask_503_when_agent_missing(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "paperqa.agent", None)  # import raises ImportError
    assert client.post("/ask", json={"question": "q"}).status_code == 503


def test_second_question_waits_in_line():
    async def main():
        gate = ask.Gate(concurrency=1, max_queue=4)
        go = threading.Event()

        def run(question, config=None, on_event=None):
            go.wait(5)
            return fake_result(question)

        async def collect(gen):
            return [json.loads(b) async for b in gen]

        t1 = asyncio.create_task(collect(ask.stream("a", AgentConfig(), gate, run)))
        await asyncio.sleep(0.05)
        s2 = ask.stream("b", AgentConfig(), gate, run)
        first = json.loads(await s2.__anext__())
        assert first == {"type": "queued", "position": 1}
        go.set()
        rest = await collect(s2)
        out1 = await t1
        assert out1[-1]["result"]["question"] == "a"
        assert rest[-1]["result"]["question"] == "b"
        await asyncio.sleep(0.05)
        assert gate.active == 0 and not gate.sem.locked() and not gate.waiting

    asyncio.run(main())


# ----------------------------------------------------------------------------- /trace, /metrics, static

def test_trace_404_and_found(client, monkeypatch):
    monkeypatch.setattr(tracing, "get", lambda tid: {"trace_id": tid} if tid == "abc" else None)
    assert client.get("/trace/missing").status_code == 404
    assert client.get("/trace/bad%20id!").status_code == 404
    assert client.get("/trace/abc").json() == {"trace_id": "abc"}


def test_dashboard_503_when_db_down(client, monkeypatch):
    def boom(*a, **k):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(tracing, "summary_by_route", boom)
    assert client.get("/dashboard/data").status_code == 503


def test_metrics_reads_results_dir(client, monkeypatch, tmp_path):
    def summary(c):
        return json.dumps({"n": 10, "correctness": c, "by_type": {}})

    (tmp_path / "summary_plain_20250101-120000.json").write_text(summary(0.5))
    (tmp_path / "summary_plain_20250102-120000.json").write_text(summary(0.6))
    (tmp_path / "summary_plain_hybrid_20250101-000000.json").write_text(summary(0.7))
    (tmp_path / "summary_plain_sub20_20250103-000000.json").write_text(summary(0.4))
    (tmp_path / "summary_broken_20250103-000000.json").write_text("{not json")
    (tmp_path / "retrieval.json").write_text(json.dumps(
        {"dense": {"recall@5": 0.5, "mrr@10": 0.4, "n": 2, "sec_per_query": 0.1, "per_question": [{"id": "q1"}]}}))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path))
    m = client.get("/metrics").json()
    assert set(m["answers"]) == {"plain", "plain_hybrid", "plain_sub20"}
    assert m["answers"]["plain"]["summary"]["correctness"] == 0.6
    assert m["answers"]["plain"]["timestamp"] == "20250102-120000"
    assert m["answers"]["plain_sub20"]["subset"] == 20 and m["answers"]["plain_sub20"]["system"] == "plain"
    assert m["retrieval"] == {"dense": {"recall@5": 0.5, "mrr@10": 0.4, "n": 2, "sec_per_query": 0.1}}


def test_metrics_missing_dir(client, monkeypatch, tmp_path):
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "nope"))
    assert client.get("/metrics").json()["answers"] == {}


def test_static_pages(client):
    for path in ("/", "/dashboard"):
        r = client.get(path)
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
        assert "script-src 'self'" in r.headers["content-security-policy"]
    assert client.get("/static/chat.js").status_code == 200
    assert client.get("/static/dashboard.js").status_code == 200
    assert client.get("/static/app.css").status_code == 200


# ----------------------------------------------------------------------------- /health

def _mock_services(qdrant_status=200):
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/collections":
            return httpx.Response(qdrant_status, json={"result": {"collections": [{"name": "chunks"}]}})
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b", "model": "qwen2.5:3b"}]})
        if req.url.path == "/healthz":
            return httpx.Response(200, text="OK")
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_health_ok(client, monkeypatch):
    monkeypatch.setattr(health, "check_postgres", lambda: {"ok": True, "papers_indexed": 3, "latency_ms": 1.0})
    monkeypatch.setattr(health, "transport", _mock_services())
    monkeypatch.setattr(get_settings(), "small_model", "qwen2.5:3b")
    monkeypatch.setattr(get_settings(), "strong_model", "qwen2.5:7b")
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and set(body["checks"]) == {"postgres", "qdrant", "ollama", "searxng"}
    assert body["checks"]["qdrant"]["collection_exists"] is True
    ol = body["checks"]["ollama"]
    assert ol["small_model_pulled"] is True and ol["strong_model_pulled"] is False and ol["models_ready"] is False
    assert body["checks"]["searxng"]["ok"] is True


def test_health_503_when_required_service_down(client, monkeypatch):
    monkeypatch.setattr(health, "check_postgres", lambda: {"ok": True, "latency_ms": 1.0})
    monkeypatch.setattr(health, "transport", _mock_services(qdrant_status=500))
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["checks"]["qdrant"] == {"ok": False, "error": "HTTP 500", "latency_ms": r.json()["checks"]["qdrant"]["latency_ms"]}


def test_health_searxng_down_is_not_fatal(client, monkeypatch):
    def handler(req):
        if req.url.path in ("/healthz", "/"):
            raise httpx.ConnectError("refused")
        return _mock_services().handle_request(req)

    monkeypatch.setattr(health, "check_postgres", lambda: {"ok": True, "latency_ms": 1.0})
    monkeypatch.setattr(health, "transport", httpx.MockTransport(handler))
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["checks"]["searxng"]["ok"] is False


# ----------------------------------------------------------------------------- feedback (no DB)

def test_feedback_validation(client):
    assert client.post("/feedback", json={"trace_id": "abc", "rating": "meh"}).status_code == 422
    assert client.post("/feedback", json={"trace_id": "a b", "rating": "up"}).status_code == 422
    assert client.post("/feedback", json={"trace_id": "x" * 65, "rating": "up"}).status_code == 422
    assert client.post("/feedback", json={"trace_id": "abc", "rating": "up",
                                          "comment": "x" * 501}).status_code == 422  # comments capped at 500


def test_feedback_export_is_testset_format(tmp_path):
    rows = [
        {"id": 1, "trace_id": "t1", "rating": "up", "comment": None, "question": "How is LoRA initialized?",
         "answer": "B is zero [1].", "route": "papers", "abstained": False, "created_at": "2025-01-01",
         "citations": [{"n": 1, "source": "paper", "arxiv_id": "2106.09685",
                        "text": "We use a random Gaussian initialization for A and zero for B, so the update is zero"}]},
        {"id": 2, "trace_id": "t2", "rating": "down", "comment": "wrong", "question": "Boiling point of tungsten?",
         "answer": "...", "route": "out_of_scope", "abstained": True, "created_at": "2025-01-01", "citations": []},
    ]
    items = [feedback.to_testset_item(r) for r in rows]
    path = tmp_path / "fb.jsonl"
    path.write_text("\n".join(json.dumps(i) for i in items) + "\n", encoding="utf-8")
    qs = load_testset(path)
    assert [q.type for q in qs] == ["single_fact", "uncovered"]
    assert qs[0].expected_answer == "B is zero [1]." and qs[0].gold[0].arxiv_id == "2106.09685"
    assert qs[0].gold[0].quote and qs[0].gold[0].quote in rows[0]["citations"][0]["text"]
    assert qs[1].expected_answer == "" and qs[1].gold == []
    assert feedback.to_testset_item(rows[1], include_feedback=True)["feedback"]["comment"] == "wrong"


# ----------------------------------------------------------------------------- DB-backed

def _pg_up() -> bool:
    try:
        with psycopg.connect(get_settings().postgres_dsn, connect_timeout=2):
            return True
    except Exception:
        return False


needs_db = pytest.mark.skipif(not _pg_up(), reason="Postgres not reachable")


@pytest.fixture
def db_client():
    with TestClient(app_module.app) as c:  # real startup: creates traces + feedback tables
        yield c


@needs_db
def test_feedback_round_trip(db_client):
    from paperqa import db

    res = fake_result("pytest feedback question " + uuid.uuid4().hex[:6])
    res.trace_id = "pytest-" + uuid.uuid4().hex
    tracing.save(res)
    try:
        assert db_client.get(f"/trace/{res.trace_id}").json()["question"] == res.question
        # one vote per answer: the first rating wins, a comment can be added to it once
        r = db_client.post("/feedback", json={"trace_id": res.trace_id, "rating": "up"})
        assert r.status_code == 201 and r.json()["rating"] == "up"
        first_id = r.json()["id"]
        r = db_client.post("/feedback", json={"trace_id": res.trace_id, "rating": "up", "comment": "clear"})
        assert r.status_code == 201 and r.json()["id"] == first_id
        assert db_client.post("/feedback", json={"trace_id": res.trace_id, "rating": "up"}).status_code == 201
        assert db_client.post("/feedback", json={"trace_id": res.trace_id, "rating": "down"}).status_code == 409
        assert db_client.post("/feedback", json={"trace_id": res.trace_id, "rating": "up",
                                                 "comment": "changed"}).status_code == 409
        assert db_client.post("/feedback", json={"trace_id": "pytest-missing", "rating": "up"}).status_code == 404
        with db.connect() as conn:
            n = conn.execute("SELECT count(*) AS n FROM feedback WHERE trace_id = %s", (res.trace_id,)).fetchone()
        assert n["n"] == 1

        r = db_client.get("/feedback/export?include_feedback=true")
        assert r.status_code == 200
        mine = [json.loads(ln) for ln in r.text.splitlines() if res.trace_id in ln]
        assert len(mine) == 1  # one item per trace
        item = mine[0]
        assert item["question"] == res.question and item["expected_answer"] == res.answer
        assert item["feedback"]["rating"] == "up" and item["feedback"]["comment"] == "clear"
        assert item["gold"][0]["arxiv_id"] == "2106.09685"
        down_only = db_client.get("/feedback/export?rating=down").text
        assert res.trace_id not in down_only

        d = db_client.get("/dashboard/data?days=1").json()
        assert d["totals"]["questions"] >= 1 and d["totals"]["feedback_up"] >= 1
        assert any(row["route"] == "papers" for row in d["by_route"])
        assert any(t["trace_id"] == res.trace_id for t in d["recent"])
    finally:
        with db.connect() as conn:
            conn.execute("DELETE FROM feedback WHERE trace_id = %s", (res.trace_id,))
            conn.execute("DELETE FROM traces WHERE trace_id = %s", (res.trace_id,))


@needs_db
def test_papers_search(db_client):
    r = db_client.get("/papers?limit=5")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"total", "limit", "offset", "items"} and body["limit"] == 5
    assert len(body["items"]) <= 5 and body["total"] >= len(body["items"])
    if body["items"]:
        p = body["items"][0]
        assert p["abs_url"].endswith(p["arxiv_id"])
        year = int(p["published"][:4])
        f = db_client.get(f"/papers?year={year}&author={p['authors'][0]}&limit=100").json()
        assert any(i["arxiv_id"] == p["arxiv_id"] for i in f["items"])
    # wildcard / quote characters are matched literally, never break the SQL
    assert db_client.get("/papers?q=%25_'%22;--").json()["total"] == 0
    assert db_client.get("/papers?limit=500").status_code == 422
