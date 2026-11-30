"""DynamoDB storage for the serverless backend: traces, feedback, answer cache, daily quota.

One table (env DDB_TABLE, or DYNAMODB_TABLE; default "paperqa"), key schema pk (S, HASH) + sk (S, RANGE), TTL
attribute `expires_at` (epoch seconds). PROVISIONED capacity keeps it inside the always-free tier
(25 RCU / 25 WCU / 25 GB). Items:

    pk                      sk                         what
    TRACE#<trace_id>        A                          full AgentResult (zlib JSON, Binary `data`)
    TRACES#<YYYY-MM>        <created_iso>#<trace_id>   small summary row for dashboard / route stats
    FEEDBACK                T#<trace_id>               the vote on one answer: id, rating, comment
                                                       (<= 500 chars), created_at, expires_at - nothing
                                                       else; the export joins the trace at export time
    COUNTER                 feedback                   n (feedback ids), up, down
    CACHE#<sha256>          A                          cached answer (zlib JSON), expires_at
    QUOTA#<YYYY-MM-DD>      A                          n questions today (UTC), expires_at

Item size stays < 400 KB: trace step inputs/outputs are truncated until the compressed trace fits.
POST /feedback is public, so its cost per request is bounded: one vote per trace (the first rating
wins; a comment can be added once to that same rating), a repeat costs one small GetItem and no
write, and the trace is read only for the first vote.
Optional env: DYNAMODB_ENDPOINT_URL (DynamoDB Local / moto), DAILY_QUESTION_QUOTA (default 80;
0 or negative = closed, every question is refused), TRACE_TTL_DAYS (default 180, 0 = keep forever),
FEEDBACK_TTL_DAYS (default 180, 0 = keep forever).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
import zlib
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import lru_cache

log = logging.getLogger(__name__)

MAX_ITEM_BYTES = 350_000  # headroom under DynamoDB's 400 KB
INDEX_QUESTION_CHARS = 500
MAX_COMMENT_CHARS = 500
TRACE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class TraceNotFound(LookupError):
    pass


class FeedbackConflict(ValueError):
    """The answer already has a different rating (or a different comment)."""


def table_name() -> str:
    return os.environ.get("DDB_TABLE") or os.environ.get("DYNAMODB_TABLE") or "paperqa"


def daily_quota() -> int:
    try:
        return int(os.environ.get("DAILY_QUESTION_QUOTA", "80"))
    except ValueError:
        return 80


@lru_cache(maxsize=1)
def _resource():
    import boto3
    from botocore.config import Config

    cfg = Config(connect_timeout=2, read_timeout=5, retries={"max_attempts": 3, "mode": "standard"})
    kw = {"config": cfg}
    endpoint = os.environ.get("DYNAMODB_ENDPOINT_URL")
    if endpoint:
        kw["endpoint_url"] = endpoint
    return boto3.resource("dynamodb", **kw)


def table():
    return _resource().Table(table_name())


def reset() -> None:
    _resource.cache_clear()


def create_table(name: str | None = None, rcu: int = 5, wcu: int = 5):
    """Create the table (local dev / tests; production gets it from the SAM template)."""
    res = _resource()
    t = res.create_table(
        TableName=name or table_name(),
        KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}, {"AttributeName": "sk", "KeyType": "RANGE"}],
        AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"},
                              {"AttributeName": "sk", "AttributeType": "S"}],
        BillingMode="PROVISIONED",
        ProvisionedThroughput={"ReadCapacityUnits": rcu, "WriteCapacityUnits": wcu},
    )
    t.wait_until_exists()
    try:
        res.meta.client.update_time_to_live(
            TableName=name or table_name(),
            TimeToLiveSpecification={"Enabled": True, "AttributeName": "expires_at"},
        )
    except Exception as e:  # noqa: BLE001 - some local emulators lack TTL
        log.info("TTL not enabled: %s", type(e).__name__)
    return t


# ----------------------------------------------------------------------------- encoding helpers


def _dec(x):
    """Python -> DynamoDB-safe values (floats as Decimal, NaN/inf dropped)."""
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, float):
        return Decimal(repr(x)) if math.isfinite(x) else None
    if isinstance(x, int):
        return x
    if isinstance(x, dict):
        return {k: _dec(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_dec(v) for v in x]
    return x


def _num(x):
    if isinstance(x, Decimal):
        return int(x) if x == x.to_integral_value() else float(x)
    return x


def _pack(obj) -> bytes:
    return zlib.compress(json.dumps(obj, default=str, ensure_ascii=False).encode("utf-8"), 6)


def _unpack(b) -> dict:
    raw = b.value if hasattr(b, "value") else b
    return json.loads(zlib.decompress(bytes(raw)).decode("utf-8"))


def _truncate(obj, n: int):
    if isinstance(obj, str):
        return obj if len(obj) <= n else obj[:n] + f"...[truncated {len(obj) - n} chars]"
    if isinstance(obj, dict):
        return {k: _truncate(v, n) for k, v in obj.items()}
    if isinstance(obj, list):
        if len(obj) > 200:
            obj = obj[:200] + [f"...[{len(obj) - 200} more]"]
        return [_truncate(v, n) for v in obj]
    return obj


def shrink_trace(d: dict, max_bytes: int = MAX_ITEM_BYTES) -> bytes:
    """Compressed trace JSON under max_bytes: progressively truncates step inputs/outputs."""
    data = _pack(d)
    n = 20_000
    while len(data) > max_bytes and n >= 50:
        d = {**d, "steps": [{**s, "input": _truncate(s.get("input"), n), "output": _truncate(s.get("output"), n)}
                            for s in d.get("steps") or []]}
        data = _pack(d)
        n //= 4
    if len(data) > max_bytes:
        d = {**d, "steps": [{**s, "input": {}, "output": {}} for s in d.get("steps") or []]}
        d = _truncate(d, 4000)
        data = _pack(d)
    return data


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="microseconds")


def _months_since(cutoff: datetime, now: datetime) -> list[str]:
    out, y, m = [], cutoff.year, cutoff.month
    while (y, m) <= (now.year, now.month):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _query_all(**kw) -> list[dict]:
    t, items = table(), []
    while True:
        r = t.query(**kw)
        items.extend(r.get("Items", []))
        if "LastEvaluatedKey" not in r:
            return items
        kw["ExclusiveStartKey"] = r["LastEvaluatedKey"]


# ----------------------------------------------------------------------------- traces


def save_trace(result) -> None:
    d = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    created = float(d.get("created_at") or time.time())
    steps = d.get("steps") or []
    ttl_days = float(os.environ.get("TRACE_TTL_DAYS", "180"))
    exp = {"expires_at": int(created + ttl_days * 86400)} if ttl_days > 0 else {}
    t = table()
    t.put_item(Item={"pk": f"TRACE#{d['trace_id']}", "sk": "A", "data": shrink_trace(d),
                     "created_at": _dec(created), **exp})
    iso = _iso(created)
    t.put_item(Item=_dec({
        "pk": f"TRACES#{iso[:7]}", "sk": f"{iso}#{d['trace_id']}",
        "trace_id": d["trace_id"], "created_at": iso,
        "question": (d.get("question") or "")[:INDEX_QUESTION_CHARS],
        "route": d.get("route") or "", "abstained": bool(d.get("abstained")),
        "used_web": bool(d.get("used_web")), "cached": bool(d.get("cached")),
        "latency_s": float(d.get("latency_s") or 0.0), "cost_usd": float(d.get("cost_usd") or 0.0),
        "n_llm_calls": int(d.get("n_llm_calls") or 0),
        "tokens_in": int(sum(s.get("input_tokens") or 0 for s in steps)),
        "tokens_out": int(sum(s.get("output_tokens") or 0 for s in steps)),
        **exp,
    }))


def get_trace(trace_id: str) -> dict | None:
    r = table().get_item(Key={"pk": f"TRACE#{trace_id}", "sk": "A"})
    item = r.get("Item")
    return _unpack(item["data"]) if item else None


def _trace_rows(days: int) -> list[dict]:
    from boto3.dynamodb.conditions import Key

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    lo = cutoff.isoformat(timespec="microseconds")
    rows = []
    for month in _months_since(cutoff, now):
        rows += _query_all(KeyConditionExpression=Key("pk").eq(f"TRACES#{month}") & Key("sk").gt(lo))
    return [{k: _num(v) for k, v in r.items()} for r in rows]


def _pct(values: list[float], p: float):
    """Postgres percentile_cont (linear interpolation)."""
    if not values:
        return None
    v = sorted(values)
    pos = p * (len(v) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(v[lo] + (v[hi] - v[lo]) * (pos - lo))


def _avg(values):
    values = list(values)
    return float(sum(values) / len(values)) if values else None


def summary_by_route(days: int = 30) -> list[dict]:
    rows = [r for r in _trace_rows(days) if not r.get("cached")]
    out = []
    for route in sorted({r["route"] for r in rows}):
        rr = [r for r in rows if r["route"] == route]
        lat = [float(r["latency_s"]) for r in rr]
        out.append({
            "route": route, "n": len(rr),
            "latency_p50_s": _pct(lat, 0.5), "latency_p95_s": _pct(lat, 0.95),
            "cost_avg_usd": _avg(float(r["cost_usd"]) for r in rr),
            "llm_calls_avg": _avg(float(r["n_llm_calls"]) for r in rr),
            "abstain_rate": _avg(float(bool(r["abstained"])) for r in rr),
            "web_rate": _avg(float(bool(r["used_web"])) for r in rr),
        })
    return out


def trace_totals(days: int) -> dict:
    rows = _trace_rows(days)
    fresh = [r for r in rows if not r.get("cached")]
    lat = [float(r["latency_s"]) for r in fresh]
    return {
        "questions": len(rows), "answered": len(fresh),
        "cost_avg_usd": _avg(float(r["cost_usd"]) for r in fresh),
        "cost_total_usd": float(sum(float(r["cost_usd"]) for r in rows)),
        "latency_p50_s": _pct(lat, 0.5), "latency_p95_s": _pct(lat, 0.95),
        "cache_hit_rate": _avg(float(bool(r.get("cached"))) for r in rows),
        "abstain_rate": _avg(float(bool(r["abstained"])) for r in rows),
        "web_rate": _avg(float(bool(r["used_web"])) for r in rows),
    }


def recent_traces(days: int, limit: int = 20) -> list[dict]:
    rows = sorted(_trace_rows(days), key=lambda r: r["sk"], reverse=True)[:limit]
    keys = ("trace_id", "created_at", "question", "route", "abstained", "used_web", "cached",
            "latency_s", "cost_usd", "n_llm_calls")
    return [{k: r.get(k) for k in keys} for r in rows]


# ----------------------------------------------------------------------------- feedback


def _conditional_failed(e: Exception) -> bool:
    return type(e).__name__ == "ConditionalCheckFailedException" or "ConditionalCheckFailed" in str(e)


def _ttl(env: str, start: float) -> dict:
    try:
        days = float(os.environ.get(env, "180"))
    except ValueError:
        days = 180.0
    return {"expires_at": int(start + days * 86400)} if days > 0 else {}


def _fb_key(trace_id: str) -> dict:
    return {"pk": "FEEDBACK", "sk": f"T#{trace_id}"}


def _fb_out(item: dict) -> dict:
    return {"id": int(item["id"]), "created_at": item["created_at"], "trace_id": item["trace_id"],
            "rating": item["rating"]}


def _amend(item: dict, rating: str, comment: str | None) -> dict:
    """A repeat vote on an answer that already has one: same rating -> idempotent (a comment may be
    added once), anything else -> FeedbackConflict. Writes only when a comment is added."""
    if item.get("rating") != rating:
        raise FeedbackConflict("this answer already has a different rating")
    have = item.get("comment")
    if comment and not have:
        try:
            table().update_item(Key=_fb_key(item["trace_id"]), UpdateExpression="SET #c = :c",
                                ConditionExpression="attribute_exists(pk) AND attribute_not_exists(#c)",
                                ExpressionAttributeNames={"#c": "comment"}, ExpressionAttributeValues={":c": comment})
        except Exception as e:  # noqa: BLE001
            if _conditional_failed(e):
                raise FeedbackConflict("this answer already has a comment") from None
            raise
    elif comment and comment != have:
        raise FeedbackConflict("this answer already has a comment")
    return _fb_out(item)


def _trace_exists(trace_id: str) -> bool:
    r = table().get_item(Key={"pk": f"TRACE#{trace_id}", "sk": "A"}, ProjectionExpression="pk")
    return "Item" in r


def feedback_add(trace_id: str, rating: str, comment: str | None) -> dict:
    """Record the vote on one answer. Raises TraceNotFound (malformed id / unknown trace) or
    FeedbackConflict (the answer already has a different rating or comment)."""
    if not isinstance(trace_id, str) or not TRACE_ID_RE.match(trace_id):
        raise TraceNotFound("malformed trace id")
    if rating not in ("up", "down"):
        raise ValueError("rating must be 'up' or 'down'")
    comment = (comment or "").strip()[:MAX_COMMENT_CHARS] or None
    t = table()
    key = _fb_key(trace_id)
    cur = t.get_item(Key=key).get("Item")  # small item, 0.5 RCU: a repeat vote stops here
    if cur:
        return _amend(cur, rating, comment)
    if not _trace_exists(trace_id):
        raise TraceNotFound(trace_id)
    r = t.update_item(Key={"pk": "COUNTER", "sk": "feedback"}, UpdateExpression="ADD n :one, #r :one",
                      ExpressionAttributeNames={"#r": rating}, ExpressionAttributeValues={":one": 1},
                      ReturnValues="UPDATED_NEW")
    fid = int(r["Attributes"]["n"])
    now = time.time()
    item = {**key, "id": fid, "created_at": _iso(now), "trace_id": trace_id, "rating": rating,
            **({"comment": comment} if comment else {}), **_ttl("FEEDBACK_TTL_DAYS", now)}
    try:
        t.put_item(Item=item, ConditionExpression="attribute_not_exists(pk)")
    except Exception as e:  # noqa: BLE001
        if not _conditional_failed(e):
            raise
        # lost a race with a concurrent first vote: undo our rating count, then treat it as a repeat
        t.update_item(Key={"pk": "COUNTER", "sk": "feedback"}, UpdateExpression="ADD #r :m",
                      ExpressionAttributeNames={"#r": rating}, ExpressionAttributeValues={":m": -1})
        cur = t.get_item(Key=key, ConsistentRead=True).get("Item")
        if not cur:
            raise
        return _amend(cur, rating, comment)
    return _fb_out(item)


def feedback_counts() -> dict:
    r = table().get_item(Key={"pk": "COUNTER", "sk": "feedback"})
    item = r.get("Item") or {}
    return {"up": int(item.get("up", 0)), "down": int(item.get("down", 0))}


def feedback_rows() -> list[dict]:
    """All votes, each joined with its trace (question, answer, route, abstained, citations).
    Admin-only (export): reads each voted trace once. Votes whose trace has expired are skipped."""
    from boto3.dynamodb.conditions import Key

    rows = _query_all(KeyConditionExpression=Key("pk").eq("FEEDBACK"))
    out, gone = [], 0
    for r in rows:
        d = {k: _num(v) for k, v in r.items() if k not in ("pk", "sk", "expires_at")}
        if "question" in d:  # legacy item that copied the trace
            d["citations"] = json.loads(d.get("citations") or "[]")
        else:
            trace = get_trace(d["trace_id"])
            if trace is None:
                gone += 1
                continue
            d.update(question=trace.get("question") or "", answer=trace.get("answer") or "",
                     route=trace.get("route"), abstained=trace.get("abstained"),
                     citations=trace.get("citations") or [])
        d.setdefault("comment", None)
        out.append(d)
    if gone:
        log.info("feedback export: %d vote(s) skipped (trace expired)", gone)
    return out


def feedback_latest_per_trace(rating: str | None = None) -> list[dict]:
    """Same as api.feedback.latest_per_trace: latest vote per trace, latest non-empty comment."""
    rows = sorted(feedback_rows(), key=lambda r: (r["trace_id"], r["created_at"], r["id"]), reverse=True)
    items: dict[str, dict] = {}
    for r in rows:
        cur = items.get(r["trace_id"])
        if cur is None:
            items[r["trace_id"]] = dict(r)
        elif not cur.get("comment") and r.get("comment"):
            cur["comment"] = r["comment"]
    out = sorted(items.values(), key=lambda r: r["id"])
    return [r for r in out if rating is None or r["rating"] == rating]


# ----------------------------------------------------------------------------- answer cache


def _now() -> float:
    return time.time()


def _cache_ttl_s() -> float:
    from paperqa.config import get_settings

    return float(get_settings().answer_cache_ttl_hours) * 3600.0


def _cache_key(question: str, config_key: str) -> str | None:
    from paperqa.serverless.bundle import get_bundle
    from paperqa.tools.cache import cache_key, normalize_question

    if not normalize_question(question):
        return None
    return cache_key(question, config_key, get_bundle().corpus_version)


def cache_get(question: str, config_key: str) -> dict | None:
    """Cached result for question/config/corpus, or None (miss, expired, error) - like tools.cache."""
    try:
        if _cache_ttl_s() <= 0:
            return None
        key = _cache_key(question, config_key)
        if key is None:
            return None
        # Plain GetItem: an UpdateItem hit counter would charge write capacity for the whole
        # (up to 350 KB) item on every hit.
        item = table().get_item(Key={"pk": f"CACHE#{key}", "sk": "A"}).get("Item")
        if not item or int(item.get("expires_at") or 0) <= int(_now()):
            return None
        return _unpack(item["data"])
    except Exception as e:  # noqa: BLE001
        log.warning("answer cache read failed: %s", type(e).__name__)
        return None


def cache_put(question: str, config_key: str, result: dict) -> None:
    try:
        ttl = _cache_ttl_s()
        if ttl <= 0:
            return
        key = _cache_key(question, config_key)
        if key is None:
            return
        data = shrink_trace(result)
        now = _now()
        table().put_item(Item={"pk": f"CACHE#{key}", "sk": "A", "data": data,
                               "created_at": int(now), "expires_at": int(now + ttl)})
    except Exception as e:  # noqa: BLE001
        log.warning("answer cache write failed: %s", type(e).__name__)


# ----------------------------------------------------------------------------- quota


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def quota_consume(limit: int | None = None) -> tuple[bool, int, int]:
    """Atomically count one question against today's quota. Returns (allowed, used, limit).
    limit <= 0 means closed: nothing is allowed (and nothing is written)."""
    limit = daily_quota() if limit is None else limit
    if limit <= 0:
        return False, 0, limit
    try:
        r = table().update_item(
            Key={"pk": f"QUOTA#{_today()}", "sk": "A"},
            UpdateExpression="ADD n :one SET expires_at = :exp",
            ConditionExpression="attribute_not_exists(n) OR n < :limit",
            ExpressionAttributeValues={":one": 1, ":limit": limit, ":exp": int(time.time()) + 3 * 86400},
            ReturnValues="UPDATED_NEW",
        )
        return True, int(r["Attributes"]["n"]), limit
    except Exception as e:  # noqa: BLE001
        if _conditional_failed(e):
            return False, limit, limit
        raise


def quota_used() -> int:
    r = table().get_item(Key={"pk": f"QUOTA#{_today()}", "sk": "A"})
    return int((r.get("Item") or {}).get("n", 0))


def ping() -> bool:
    """Cheap reachability check (one eventually consistent GetItem = 0.5 RCU)."""
    table().get_item(Key={"pk": "HEALTH", "sk": "A"})
    return True
