"""Déclare C10–C16 (Phase C-bis) dans le registre AVANT exécution."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skuld_v4 import registry as RG  # noqa: E402


def canon(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    man_hash = hashlib.sha256((ROOT / "data" / "v4" / "manifest.json").read_bytes()).hexdigest()
    f = pd.read_parquet(ROOT / "data" / "v4" / "features_v4.parquet", columns=None)
    schema = sorted(c for c in f.columns if c.startswith(("ts_", "cs_", "csb_", "ctx_")))
    schema_hash = sha(canon(schema))
    trials = [
        ("C10", "M3 LGB log-RV + smearing Duan + Ledoit-Wolf", dict(h=[5, 10, 20, 60], targets=["sigma", "r_raw", "eps_neut"], model="LightGBM l2 log_rv_h, HAR lags + ctx", calib="train E[r2/s2]=1"), [0]),
        ("C11", "Calibration causale mu (k_cs) + nu (Student-t) sur sigma_M3", dict(h=[5, 10, 20, 60], targets=["r_raw", "eps_neut"], calib="expanding window, delai h, nu estime"), [0]),
        ("C12", "M1_lgb_clean (CS+CSB+ctx only, 5 seeds, target vol-scaled)", dict(h=[10, 20, 60], targets=["r_raw", "eps_neut"], seeds=[0, 1, 2, 3, 4], features="CS+CSB+ctx (sans TS)"), [0, 1, 2, 3, 4]),
        ("C13", "M1_rank LambdaRank (CS+CSB+ctx, 5 seeds)", dict(h=[10, 20, 60], targets=["r_raw", "eps_neut"], seeds=[0, 1, 2, 3, 4], objective="lambdarank"), [0, 1, 2, 3, 4]),
        ("C14", "M2_tf_v2 (CS+CSB + gating contexte, loss IC)", dict(h=[10, 20, 60], targets=["r_raw", "eps_neut"], d_model=32, heads=2, seq=20, seeds=[0, 1], loss="IC + Huber"), [0, 1]),
        ("C15", "E_v2 ensemble horizon-specialist (k_cs causal, sigma_M3)", dict(h=[10, 20, 60], targets=["r_raw", "eps_neut"], selection="par horizon, IC passe"), [0]),
        ("C16", "CQR Mondrian final sur (E_v2, sigma_M3) + gel OOF c-bis", dict(h=[5, 10, 20, 60], targets=["r_raw", "eps_neut"], alpha=0.2), [0]),
    ]
    out = []
    for tid, name, cfg, seeds in trials:
        rec = RG.append({"type": "trial", "phase": "C-bis", "trial_id": tid, "model": name, "h": cfg.get("h"),
                         "targets": cfg.get("targets"), "seed_set": seeds, "config_hash": sha(canon(cfg)),
                         "feature_schema_hash": schema_hash, "data_manifest_hash": man_hash,
                         "n_cumule_before": RG.counters()["n_cumule"]})
        out.append((tid, rec["seq"], rec["hash"][:12]))
    print(json.dumps(out)); print(RG.counters())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
