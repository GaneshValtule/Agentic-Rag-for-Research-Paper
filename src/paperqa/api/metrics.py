"""Latest evaluation scores read from the results directory written by paperqa.eval.*.

answers.py writes  summary_<system>[_sub<N>]_<YYYYmmdd-HHMMSS>.json
retrieval.py writes retrieval.json (+ retrieval.md)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

SUMMARY_RE = re.compile(r"^summary_(?P<system>.+?)(?:_sub(?P<subset>\d+))?_(?P<ts>\d{8}-\d{6})\.json$")


def results_dir() -> Path:
    return Path(os.environ.get("RESULTS_DIR", "results"))


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def latest() -> dict:
    """Newest summary per system (CI subset runs are kept apart as '<system>_sub<N>')."""
    root = results_dir()
    newest: dict[str, tuple[str, Path, re.Match]] = {}
    if root.is_dir():
        for p in root.glob("summary_*.json"):
            m = SUMMARY_RE.match(p.name)
            if not m:
                continue
            key = m["system"] + (f"_sub{m['subset']}" if m["subset"] else "")
            if key not in newest or m["ts"] > newest[key][0]:
                newest[key] = (m["ts"], p, m)

    systems = {}
    for key, (ts, p, m) in sorted(newest.items()):
        summary = _read_json(p)
        if summary is None:
            continue
        systems[key] = {
            "system": m["system"],
            "subset": int(m["subset"]) if m["subset"] else None,
            "timestamp": ts,
            "file": p.name,
            "summary": summary,
        }

    retrieval = _read_json(root / "retrieval.json") if root.is_dir() else None
    if retrieval:
        # per-question ranks are large and only useful offline
        retrieval = {mode: {k: v for k, v in r.items() if k != "per_question"} for mode, r in retrieval.items()
                     if isinstance(r, dict)}
    return {"results_dir": str(root), "answers": systems, "retrieval": retrieval}
