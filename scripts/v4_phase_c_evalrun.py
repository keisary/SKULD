"""Évalue les OOF Phase C présents dans data/v4/phase_c/oof_*.parquet → reports/v4_phase_c_metrics.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from skuld_v4 import phase_c_pipeline as PL  # noqa: E402
from skuld_v4 import phase_c_eval as EV  # noqa: E402
import v4_phase_c_run as RUN  # noqa: E402

PC = PL.PC
MODELS = ["B0", "B1", "B2", "M1_lgb", "M2_tf", "E", "M1_lgb_clean", "M1_rank", "M2_tf_v2", "E_v2"]
ABL = ["B1_ts", "B1_cs"]


def main() -> int:
    df, blocks = PL.load_merged()
    blk = pd.Series(blocks)
    sp500 = {h: RUN.sp500_series(df, h) for h in PL.H_LIST}
    sigma = RUN.load_sigma(df)
    out = {}
    for m in MODELS + ABL:
        f = PC / f"oof_{m}.parquet"
        if not f.exists():
            continue
        o = pd.read_parquet(f, columns=None)
        sig_use = {h: o[f"sigma_{h}"].to_numpy(float) for h in PL.H_LIST}
        out[m] = RUN.eval_oof(df, m, sig_use, blocks, sp500)
        print("eval", m, "done", flush=True)
    (ROOT / "reports" / "v4_phase_c_metrics.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    for m, res in out.items():
        line = []
        for h in PL.H_LIST:
            r = res.get(f"{h}_eps_neut", {})
            line.append(f"h{h} IC {r.get('ic_cs', float('nan')):.4f} tDK {r.get('t_dk', float('nan')):.2f} crps {r.get('crps', float('nan')):.1f}")
        print(m, " | ".join(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
