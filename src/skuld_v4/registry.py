"""Registre append-only des essais (hash chain) — SKULD v4.

Chaque ligne = un objet JSON canonique :
  {"seq": int, "ts_utc": str, "type": str, ...payload..., "prev_hash": hex, "hash": hex}

`hash = sha256(prev_hash + json_canonique(entrée sans "hash"))`.
Aucune réécriture : `append` ajoute, `verify` recalcule la chaîne complète.
Valeurs inconnues = null (jamais 0).
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = ROOT / "registry" / "trials_registry.jsonl"
GENESIS = "0" * 64


def _canon(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_hash(prev_hash: str, payload: dict) -> str:
    return hashlib.sha256((prev_hash + _canon(payload)).encode("utf-8")).hexdigest()


def read_entries(path: Path | None = None) -> list[dict]:
    p = Path(path or REGISTRY_PATH)
    if not p.exists():
        return []
    out = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def last_hash(entries: list[dict] | None = None) -> str:
    entries = read_entries() if entries is None else entries
    return entries[-1]["hash"] if entries else GENESIS


def append(entry: dict, path: Path | None = None) -> dict:
    """Ajoute une entrée à la chaîne (append-only, flush + fsync)."""
    p = Path(path or REGISTRY_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    entries = read_entries(p)
    seq = (entries[-1]["seq"] + 1) if entries else 1
    payload = {"seq": seq, "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    payload.update({k: v for k, v in entry.items() if k not in ("seq", "hash", "prev_hash")})
    prev = last_hash(entries)
    rec = dict(payload)
    rec["prev_hash"] = prev
    rec["hash"] = compute_hash(prev, payload)
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(_canon(rec) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return rec


def verify(path: Path | None = None) -> dict:
    """Vérifie la chaîne complète. Retourne {ok, n, errors}. """
    entries = read_entries(path)
    errors: list[str] = []
    prev = GENESIS
    for i, e in enumerate(entries):
        payload = {k: v for k, v in e.items() if k not in ("hash", "prev_hash")}
        if e.get("prev_hash") != prev:
            errors.append(f"seq {e.get('seq')}: prev_hash mismatch")
        if e.get("hash") != compute_hash(prev, payload):
            errors.append(f"seq {e.get('seq')}: hash mismatch")
        if e.get("seq") != i + 1:
            errors.append(f"line {i}: seq != {i + 1}")
        prev = e.get("hash", "")
    return {"ok": not errors, "n": len(entries), "errors": errors[:20], "head": prev}


def counters(path: Path | None = None) -> dict:
    """Compteurs canoniques lus depuis la dernière entrée `meta`. """
    entries = read_entries(path)
    out = {"n_cumule": None, "n_era": None, "n_forward": None, "n_eff_conservative": None}
    for e in entries:
        if e.get("type") == "meta":
            for k in out:
                if k in e:
                    out[k] = e[k]
    return out
