"""Serverless serving backend: AWS Lambda + DynamoDB + an embedded index bundle (no Postgres,
Qdrant or SearxNG servers).

    SERVING_BACKEND=serverless  ->  paperqa.serverless.activate() rebinds what the agent and API use:

    paperqa.retrieval.search        -> paperqa.serverless.retrieval (EmbeddedRetriever over the bundle)
    paperqa.tools.web.search        -> Wikipedia + arXiv + Semantic Scholar APIs
    paperqa.tools.metadata.*        -> SQLite (bundle meta.sqlite)
    paperqa.tools.cache.*           -> DynamoDB answer cache (TTL)
    paperqa.tracing.*               -> DynamoDB traces
    paperqa.api.feedback / store / health -> DynamoDB / SQLite / serverless checks
    paperqa.llm.complete            -> same, bounded by the per-question deadline
    paperqa.db.connect              -> raises (nothing may reach Postgres)

The shared modules have no backend registry, so this is done by rebinding module attributes that
callers look up at call time; `deactivate()` restores everything (tests).
"""

from __future__ import annotations

import functools
import logging
import os
import sys
import types

log = logging.getLogger(__name__)

_MISSING = object()
_saved: list[tuple[object, str, object]] = []
_saved_modules: dict[str, object] = {}
_active = False


def enabled() -> bool:
    return os.environ.get("SERVING_BACKEND", "").strip().lower() == "serverless"


def is_active() -> bool:
    return _active


def _patch(obj, name: str, value) -> None:
    _saved.append((obj, name, getattr(obj, name, _MISSING)))
    setattr(obj, name, value)


def _set_module(name: str, module: types.ModuleType) -> None:
    _saved_modules.setdefault(name, sys.modules.get(name))
    sys.modules[name] = module


def _as_db_error(fn, passthrough: tuple[type[BaseException], ...] = ()):
    """Storage failures surface to the API as psycopg.Error, which it already maps to 503.
    LookupError and the `passthrough` types are domain outcomes and propagate unchanged."""
    from paperqa.serverless.compat import db_error_class
    from paperqa.serverless.util import safe_error

    err = db_error_class()
    keep = (LookupError, err, *passthrough)

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except keep:
            raise
        except Exception as e:  # noqa: BLE001 - botocore / sqlite errors
            log.warning("storage error in %s: %s", fn.__name__, safe_error(e))
            raise err(f"storage unavailable ({type(e).__name__})") from None

    return wrapper


def _no_postgres(*_a, **_kw):
    from paperqa.serverless.compat import db_error_class

    raise db_error_class()("Postgres is not available in serverless mode")


def activate(force: bool = False) -> bool:
    """Rebind the agent/API backends to the serverless implementations. Idempotent.
    Returns True when the serverless backend is active."""
    global _active
    if _active:
        return True
    if not (force or enabled()):
        return False

    from paperqa.serverless.compat import ensure_psycopg

    ensure_psycopg()

    from paperqa.serverless import metadata as smeta
    from paperqa.serverless import retrieval as sretr
    from paperqa.serverless import storage
    from paperqa.serverless import web as sweb

    # retrieval: the agent does `from paperqa.retrieval.search import Retriever, Filters` lazily
    import paperqa.retrieval as retrieval_pkg

    _set_module("paperqa.retrieval.search", sretr)
    _patch(retrieval_pkg, "search", sretr)
    nodes = sys.modules.get("paperqa.agent.nodes")
    if nodes is not None and hasattr(nodes, "get_retriever"):
        nodes.get_retriever.cache_clear()

    # per-question time budget for model calls (see deadline.py)
    import paperqa.llm as llm
    from paperqa.serverless import deadline

    if not getattr(llm.complete, "__paperqa_deadline__", False):
        _patch(llm, "complete", deadline.wrap_complete(llm.complete))

    # nothing may reach Postgres
    import paperqa.db as db

    _patch(db, "connect", _no_postgres)

    # tools the agent imports by name at call time
    import paperqa.tools.cache as cache
    import paperqa.tools.metadata as metadata
    import paperqa.tools.web as web

    _patch(web, "search", sweb.search)
    _patch(metadata, "query_papers", smeta.query_papers)
    _patch(metadata, "count_papers", smeta.count_papers)
    _patch(cache, "get_answer", storage.cache_get)
    _patch(cache, "put_answer", storage.cache_put)

    import paperqa.tracing as tracing

    _patch(tracing, "init_schema", lambda: None)
    _patch(tracing, "save", storage.save_trace)
    _patch(tracing, "get", _as_db_error(storage.get_trace))
    _patch(tracing, "summary_by_route", _as_db_error(storage.summary_by_route))

    # API modules (only if FastAPI is installed)
    try:
        import paperqa.api.feedback as feedback
        import paperqa.api.health as health
        import paperqa.api.store as store
    except ImportError:
        feedback = health = store = None
    if feedback is not None:
        def add(trace_id: str, rating: str, comment: str | None) -> dict:
            try:
                return storage.feedback_add(trace_id, rating, comment)
            except storage.TraceNotFound as e:
                raise feedback.TraceNotFound(trace_id) from e
            except storage.FeedbackConflict as e:
                raise feedback.FeedbackConflict(str(e)) from None

        _patch(feedback, "init_schema", lambda: None)
        _patch(feedback, "_ensure", lambda: None)
        _patch(feedback, "add", _as_db_error(add, passthrough=(feedback.FeedbackConflict,)))
        _patch(feedback, "counts", _as_db_error(storage.feedback_counts))
        _patch(feedback, "latest_per_trace", _as_db_error(storage.feedback_latest_per_trace))
        _patch(store, "search_papers", _as_db_error(smeta.search_papers))
        _patch(store, "trace_totals", _as_db_error(storage.trace_totals))
        _patch(store, "recent_traces", _as_db_error(storage.recent_traces))
        from paperqa.serverless import health as shealth

        _patch(health, "run_checks", shealth.run_checks)
        _patch(health, "check_postgres", lambda: {"ok": False, "error": "not used in serverless mode"})

    _active = True
    log.info("serverless backend active")
    return True


def deactivate() -> None:
    """Undo activate() (tests)."""
    global _active
    while _saved:
        obj, name, old = _saved.pop()
        if old is _MISSING:
            if hasattr(obj, name):
                delattr(obj, name)
        else:
            setattr(obj, name, old)
    for name, mod in _saved_modules.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod
    _saved_modules.clear()
    nodes = sys.modules.get("paperqa.agent.nodes")
    if nodes is not None and hasattr(nodes, "get_retriever"):
        nodes.get_retriever.cache_clear()
    _active = False
