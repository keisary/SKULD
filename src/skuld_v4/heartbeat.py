"""Heartbeat append-only (flush immédiat) pour les agents v4."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "runs" / "v4_phase_ab"


def _utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def beat(agent: str, phase: str, step: str, status: str = "ok", elapsed_s: float | None = None,
         next_step: str | None = None, error: str | None = None, base_dir: Path | None = None) -> Path:
    """Ajoute une ligne JSONL et flush immédiatement. Append-only."""
    d = Path(base_dir or DEFAULT_DIR)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"heartbeat_{agent}.jsonl"
    rec = {"ts_utc": _utcnow(), "phase": phase, "step": step, "status": status,
           "elapsed_s": elapsed_s, "next_step": next_step, "error": error}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return p
