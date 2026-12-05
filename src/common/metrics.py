"""Append-safe logging to results/metrics.json. Owned by the main agent.

Key layout: metrics[f"{iso3}/{subset}/{model}"][cv_scheme] = evaluate(...) dict,
plus metrics[...]["meta"] for free-form info (features used, params, timestamp).
"""
from __future__ import annotations

import fcntl
import json
import time
from pathlib import Path

from .config import ROOT

METRICS = ROOT / "results" / "metrics.json"


def log_metrics(iso3: str, subset: str, model: str, cv_scheme: str, metrics: dict,
                meta: dict | None = None) -> None:
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    lock = METRICS.with_suffix(".lock")
    with open(lock, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        data = json.loads(METRICS.read_text()) if METRICS.exists() else {}
        entry = data.setdefault(f"{iso3}/{subset}/{model}", {})
        entry[cv_scheme] = metrics
        m = entry.setdefault("meta", {})
        m.update(meta or {})
        m["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        METRICS.write_text(json.dumps(data, indent=2, sort_keys=True))
        fcntl.flock(lf, fcntl.LOCK_UN)
