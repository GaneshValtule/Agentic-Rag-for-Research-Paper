"""Per-question time budget (Lambda bills until the response ends; its timeout is 120 s).

The Lambda app sets a deadline when /ask starts. `paperqa.llm.complete` is wrapped (by activate)
so that once the budget is used up no new model call starts and an in-flight call is abandoned
with `llm.LLMError`; the agent's nodes absorb that and abstain gracefully, so the stream still
ends with a normal result event. One question runs per Lambda instance, so a process-wide
deadline is enough.
"""

from __future__ import annotations

import threading
import time

_deadline: float | None = None
_owner: object | None = None


def start(seconds: float) -> object:
    global _deadline, _owner
    token = object()
    _deadline, _owner = time.monotonic() + seconds, token
    return token


def clear(token: object) -> None:
    global _deadline, _owner
    if _owner is token:
        _deadline, _owner = None, None


def expire(token: object) -> None:
    """The response was cut off: keep the budget exhausted so the orphaned agent thread (threads
    cannot be cancelled) fails its remaining model calls fast instead of running on unbilled-for
    work; the next question's start() replaces it."""
    global _deadline, _owner
    if _owner is token:
        _deadline, _owner = time.monotonic(), None


def remaining() -> float | None:
    d = _deadline
    return None if d is None else d - time.monotonic()


def wrap_complete(orig):
    def complete(prompt, **kw):
        rem = remaining()
        if rem is None:
            return orig(prompt, **kw)
        from paperqa.llm import LLMError

        if rem <= 1.0:
            raise LLMError("time budget for this question used up")
        box: dict = {}

        def target():
            try:
                box["r"] = orig(prompt, **kw)
            except BaseException as e:  # noqa: BLE001 - re-raised in the caller's thread
                box["e"] = e

        t = threading.Thread(target=target, name="llm-call", daemon=True)
        t.start()
        t.join(rem)
        if t.is_alive():
            raise LLMError("the model did not answer within the time budget")
        if "e" in box:
            raise box["e"]
        return box["r"]

    complete.__wrapped__ = orig
    complete.__paperqa_deadline__ = True
    return complete
