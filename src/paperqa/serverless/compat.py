"""Import shims so the shared modules load in a slim Lambda package without psycopg/qdrant-client.

The shared modules (api.app, tracing, tools.cache, tools.metadata, api.feedback, api.health, db)
import psycopg at module level even though, in serverless mode, every function that would use it
is rebound by `paperqa.serverless.activate`. When psycopg is not installed, `ensure_psycopg()`
registers a tiny stand-in package whose `connect()` always raises, so a missed rebinding fails
loudly instead of silently talking to a database.
"""

from __future__ import annotations

import importlib.util
import sys
import types


class _StubError(Exception):
    """psycopg.Error stand-in (API handlers catch it and answer 503)."""


def _no_postgres(*_a, **_kw):
    raise _StubError("Postgres is not available in serverless mode")


def ensure_psycopg() -> bool:
    """Install the stand-in psycopg if the real one is missing. Returns True if a stub was installed."""
    if "psycopg" in sys.modules and sys.modules["psycopg"] is not None:
        return getattr(sys.modules["psycopg"], "__paperqa_stub__", False)
    try:
        if importlib.util.find_spec("psycopg") is not None:
            import psycopg  # noqa: F401 - real driver present (dev machine)

            return False
    except Exception:  # noqa: BLE001 - broken install (no libpq): fall through to the stub
        pass
    pg = types.ModuleType("psycopg")
    pg.__paperqa_stub__ = True
    pg.Error = _StubError
    pg.OperationalError = type("OperationalError", (_StubError,), {})
    pg.DatabaseError = type("DatabaseError", (_StubError,), {})
    pg.Connection = type("Connection", (), {})
    pg.connect = _no_postgres
    rows = types.ModuleType("psycopg.rows")
    rows.dict_row = lambda cursor: None
    typ = types.ModuleType("psycopg.types")
    js = types.ModuleType("psycopg.types.json")

    class Jsonb:  # noqa: D401 - value holder only
        def __init__(self, obj, dumps=None):
            self.obj = obj

    js.Jsonb = Jsonb
    typ.json = js
    pg.rows, pg.types = rows, typ
    sys.modules.update({"psycopg": pg, "psycopg.rows": rows, "psycopg.types": typ, "psycopg.types.json": js})
    return True


def db_error_class() -> type[BaseException]:
    """The psycopg.Error class the API catches (real or stub)."""
    ensure_psycopg()
    return sys.modules["psycopg"].Error
