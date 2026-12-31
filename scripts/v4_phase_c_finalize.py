"""Finalisation Phase C : OOF gelé + SHA256 + manifeste + LOYO + compteurs registre."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skuld_v4 import phase_c_pipeline as PL  # noqa: E402
from skuld_v4 import phase_c_eval as EV  # noqa: E402
from skuld_v4 import registry as RG  # noqa: E402

PC = PL.PC


def main() -> int:
    df, blocks = PL.load_merged()
    parts = []
    for m in ("B0", "B1", "B2", "M1_lgb", "M2_tf", "E"):
        f = PC / f"oof_{m}.parquet"
        if not f.exists():
            continue
        o = pd.read_parquet(f)
        muc = [c for c in o.columns if c.startswith("mu_")]
        if not parts:
            parts.append(o[["ts", "code"] + [c for c in o.columns if c.startswith("sigma_")]].reset_index(drop=True))
        parts.append(o[muc].rename(columns={c: f"{m}_{c}" for c in muc}).reset_index(drop=True))
    out = pd.concat(parts, axis=1)
    fd = ROOT / "data" / "v4" / "frozen"
    fd.mkdir(parents=True, exist_ok=True)
    fp = fd / "skuld_v4_axe1_oof.parquet"
    out.to_parquet(fp, index=False)
    sha = hashlib.sha256(fp.read_bytes()).hexdigest()
    man_p = ROOT / "data" / "v4" / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    man["artifacts"]["frozen/skuld_v4_axe1_oof.parquet"] = {"sha256": sha, "bytes": int(fp.stat().st_size)}
    man_p.write_text(json.dumps(man, indent=1), encoding="utf-8")

    # LOYO (IC annuel) pour M1_lgb et E, h=20 eps_neut
    loyo = {}
    for m in ("B1", "M1_lgb", "M2_tf", "E"):
        f = PC / f"oof_{m}.parquet"
        if not f.exists():
            continue
        o = pd.read_parquet(f)
        if "mu_20_eps_neut" not in o.columns:
            continue
        d = df[["ts", "code"]].copy()
        d["pred"] = o["mu_20_eps_neut"].to_numpy(float); d["tgt"] = df["eps_neut_bps_20"].to_numpy(float)
        d = d.dropna()
        d["year"] = pd.DatetimeIndex(d["ts"]).year
        ic = {int(y): float(EV.daily_ic(g, "pred", "tgt").mean()) for y, g in d.groupby("year") if len(g) > 500}
        d2 = d[d["year"] != 2020]
        ic["_without_2020"] = float(EV.daily_ic(d2, "pred", "tgt").mean())
        ic["_n_positive"] = int(sum(v > 0 for k, v in ic.items() if isinstance(k, int)))
        ic["_n_years"] = len([k for k in ic if isinstance(k, int)])
        loyo[m] = ic
    (ROOT / "reports" / "v4_phase_c_loyo.json").write_text(json.dumps(loyo, indent=1), encoding="utf-8")

    # compteurs : 9 essais déclarés (C01..C09) exécutés
    n_after = 72 + 9
    if RG.counters().get("n_era") == 9:
        rec = {"seq": RG.read_entries()[-1]["seq"]}
    else:
        rec = RG.append({"type": "meta", "n_cumule": n_after, "n_era": 9, "n_forward": 0, "n_eff_conservative": 82,
                         "phase": "C", "note": "Phase C : 9 essais C01..C09 executes (budget <=16, plafond 88). "
                                               "Fix labels v4 (eps_neut en bps, facteurs ffilles) applique en Phase C."})
    outj = {"oof_sha256": sha, "oof_rows": int(len(out)), "oof_cols": len(out.columns),
            "n_cumule": n_after, "n_era": 9, "registry_seq": rec["seq"], "loyo": loyo}
    (ROOT / "reports" / "v4_phase_c_finalize.json").write_text(json.dumps(outj, indent=1), encoding="utf-8")
    print("sha", sha, "rows", len(out), "cols", len(out.columns), "counters", RG.counters())
    for m, ic in loyo.items():
        print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ic.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
