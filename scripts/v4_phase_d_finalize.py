"""Phase D — finalisation : gel des poids/PnL, SHA256, manifeste, registre N=96."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import ast
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skuld_v4 import registry as RG  # noqa: E402

V4 = ROOT / "data" / "v4"


def main() -> int:
    res = json.loads((ROOT / "reports" / "v4_phase_d_results.json").read_text(encoding="utf-8"))
    for k, v in list(res.items()):
        if isinstance(v, dict):
            for kk, vv in list(v.items()):
                if isinstance(vv, str) and vv.startswith("{"):
                    try:
                        res[k][kk] = eval(vv, {"__builtins__": {}}, {"nan": float("nan"), "inf": float("inf")})
                    except Exception:
                        pass
    cfgs = [k for k in res if k.startswith("D0")]
    print("configs:", cfgs)
    # meilleur config sur SR swap 1x
    best = max(cfgs, key=lambda k: res[k]["swap_x1.0"]["sr"])
    print("best:", best, res[best]["swap_x1.0"]["sr"])
    W = pd.read_parquet(V4 / "phase_d" / f"w_{best}.parquet")
    pn = pd.read_parquet(V4 / "phase_d" / f"pnl_{best}.parquet")
    fro = pd.concat([W, pn], axis=1)
    fro.index.name = "ts"
    fp = V4 / "frozen" / "skuld_v4_phase_d_weights_pnl.parquet"
    fro.reset_index().to_parquet(fp, index=False)
    sha = hashlib.sha256(fp.read_bytes()).hexdigest()
    manp = V4 / "manifest.json"
    man = json.loads(manp.read_text(encoding="utf-8"))
    man["artifacts"]["frozen/skuld_v4_phase_d_weights_pnl.parquet"] = {
        "sha256": sha, "bytes": int(fp.stat().st_size), "config": best}
    manp.write_text(json.dumps(man, indent=1), encoding="utf-8")
    c = RG.counters()
    if c.get("n_cumule", 0) < 96:
        rec = RG.append({"type": "meta", "n_cumule": 96, "n_era": 24, "n_forward": 0, "n_eff_conservative": 97,
                         "phase": "D", "note": "Phase D Axe 2 : D01-D08 declares et executes (QP w+/w-, tranche 1/20, "
                                               "swaps PIT funding_pit + stress x0/1/1.5/2, DSR/PBO/SPA)."})
        print("meta seq", rec["seq"])
    print("counters", RG.counters(), "verify", RG.verify()["ok"])
    # table lisible
    rows = []
    for k in cfgs:
        r = res[k]
        rows.append({"cfg": k, "SR_0": round(r["swap_x0.0"]["sr"], 3), "SR_1": round(r["swap_x1.0"]["sr"], 3),
                     "SR_1.5": round(r["swap_x1.5"]["sr"], 3), "SR_2": round(r["swap_x2.0"]["sr"], 3),
                     "DSR": round(r["dsr"], 3), "turn": round(r["swap_x1.0"]["turnover_ann"], 2),
                     "maxdd/vol": round(r["swap_x1.0"]["maxdd_over_vol"], 2),
                     "ph_min": round(r["swap_x1.0"]["phase_sr_min"], 2),
                     "ph_med": round(r["swap_x1.0"]["phase_sr_med"], 2),
                     "ph_max": round(r["swap_x1.0"]["phase_sr_max"], 2),
                     "tc_bps": round(r["swap_x1.0"]["tc_bps"], 1),
                     "carryL": round(r["swap_x1.0"]["carry_long_bps"], 1),
                     "carryS": round(r["swap_x1.0"]["carry_short_bps"], 1)})
    print(pd.DataFrame(rows).to_string())
    print("pbo", res.get("_pbo_cscv"), "spa", res.get("_spa"))
    out = {"best": best, "sha": sha, "table": rows, "pbo": res.get("_pbo_cscv"), "spa": res.get("_spa"),
           "loyo_best": res[best].get("loyo"), "counters": RG.counters()}
    (ROOT / "reports" / "v4_phase_d_finalize.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
