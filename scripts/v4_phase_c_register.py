"""Déclare les essais de la Phase C dans le registre (append-only, hash chain) AVANT exécution.

Chaque entrée : id, modèle, h, targets, config_hash, feature_schema_hash, data_manifest_hash, seed_set.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skuld_v4 import registry as RG  # noqa: E402


def sha_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def canon(d) -> str:
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def main() -> int:
    man = ROOT / "data" / "v4" / "manifest.json"
    man_hash = hashlib.sha256(man.read_bytes()).hexdigest()
    f = pd.read_parquet(ROOT / "data" / "v4" / "features_v4.parquet", columns=None)
    schema = sorted(c for c in f.columns if c.startswith(("ts_", "cs_", "csb_", "ctx_")))
    schema_hash = sha_str(canon(schema))
    qc = json.loads((ROOT / "reports" / "v4_qc.json").read_text(encoding="utf-8"))
    folds_hash = sha_str(canon(qc["labels"]["splits"]))

    trials = [
        ("C01", "B0 (mu=0, loi t sigma_HAR)", dict(h=list((5, 10, 20, 60)), targets=["r_raw", "eps_neut"],
                                                   sigma="HAR+smearing", nu=5.0), [0]),
        ("C02", "B1 ridge pooling hierarchique (bloc+code)", dict(h=list((5, 10, 20, 60)),
                                                                  targets=["r_raw", "eps_neut"],
                                                                  alpha_grid=[1, 10, 100, 1000],
                                                                  features="all 105 + block onehot + code onehot"), [0]),
        ("C03", "B1 ablation TS / CS / TS+CS+Contexte @ h20 eps_neut", dict(h=[20], targets=["eps_neut"],
                                                                            sets=["ts only", "cs only", "all"]), [0]),
        ("C04", "B2 B1 + HMM 2 etats filtre forward (vol, dispersion)", dict(h=list((5, 10, 20, 60)),
                                                                             targets=["r_raw", "eps_neut"]), [0]),
        ("C05", "M1_lgb LightGBM huber pooled (3 seeds)", dict(h=list((5, 10, 20, 60)), targets=["r_raw", "eps_neut"],
                                                              params="huber, depth4, leaves15, min_data 300, lr .02, ff .65, l2 8",
                                                              seeds=[0, 1, 2]), [0, 1, 2]),
        ("C06", "M3 HAR + LGB log-RV (smearing Duan)", dict(h=list((5, 10, 20, 60)), targets=["sigma"]), [0]),
        ("C07", "M2_tf Panel Transformer v4 (hybride 0.4 IC + 0.4 Huber + 0.2 Pinball)", dict(
            h=list((5, 10, 20, 60)), targets=["r_raw", "eps_neut"], d_model=32, heads=2, layers=1, seq=20,
            dropout=0.2, wd=1e-3, ema=True, grad_clip=5.0), [0, 1]),
        ("C08", "E stacking OOF non-negatif (B1 + M1 + M2), retreci vers equipondere", dict(
            h=list((5, 10, 20, 60)), targets=["r_raw", "eps_neut"], constraint="w>=0, sum w=1, shrink 0.5"), [0]),
        ("C09", "CQR Mondrian (bloc x h x tercile vol), delai h", dict(
            h=list((5, 10, 20, 60)), targets=["r_raw", "eps_neut"], alpha=0.2), [0]),
    ]
    out = []
    for tid, name, cfg, seeds in trials:
        entry = {"type": "trial", "phase": "C", "trial_id": tid, "model": name,
                 "h": cfg.get("h"), "targets": cfg.get("targets"),
                 "seed_set": seeds, "config_hash": sha_str(canon(cfg)),
                 "feature_schema_hash": schema_hash, "data_manifest_hash": man_hash,
                 "folds_hash": folds_hash, "n_cumule_before": RG.counters()["n_cumule"]}
        rec = RG.append(entry)
        out.append((tid, rec["seq"], rec["hash"][:12]))
    print(json.dumps(out))
    print("counters:", RG.counters())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
