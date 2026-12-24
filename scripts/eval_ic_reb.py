"""IC journalier sur les dates de rebalancement uniquement (def. A1) pour A2."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import exp_v3_panel_mlp as E  # noqa: E402
from skuld import evalp  # noqa: E402
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
H = 20


def load_preds(pred_dir: Path, pattern: str):
    fs = sorted(pred_dir.glob(pattern))
    if not fs:
        return None
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    return d.reset_index(drop=True)


def score_audit(d: pd.DataFrame, reb) -> dict:
    """Dates / rows and how many rebalance dates have a constant score across assets."""
    dd = d[d["ts"].isin(reb)].drop_duplicates(["ts", "code"], keep="last")
    g = dd.groupby("ts")["score"].std()
    return {"n_dates": int(dd["ts"].nunique()), "n_rows": int(len(dd)),
            "n_dates_const_score": int((~np.isfinite(g) | (g < 1e-12)).sum()),
            "min_rows_per_date": int(dd.groupby("ts").size().min())}


def main():
    PD = ROOT / "data" / "panel_v3" / "1d"
    ts = pd.concat([pd.read_parquet(PD / f"{c}.parquet", columns=["ts"]) for c in CODES_V3],
                   ignore_index=True)["ts"]
    reb = set(evalp.rebalance_dates(evalp.weekday_dates(ts), H)[:-1])
    out = {"meta": {"ic_def": "evalp.ic_daily sur les dates de rebalancement h=20 uniquement "
                              "(meme def que A1 exp_v3_rank.json)", "lag": H - 1,
                    "source": "scripts/eval_ic_reb.py"},
           "variants": {}, "score_audit": {}}

    mlp_dir = ROOT / "out" / "preds_v3_panel_mlp" / "h20"
    for variant in ("panel_ctx", "panel_flat", "panel_ctx_skip"):
        for seed in (0, 1):
            d = load_preds(mlp_dir, f"{variant}_f*_s{seed}.parquet")
            if d is None:
                continue
            dd = d[d["ts"].isin(reb)]
            out["variants"][f"mlp/{variant}/s{seed}"] = evalp.ic_daily(dd, score_col="score", ret_col="r_h20", lag=H - 1)
            out["score_audit"][f"mlp/{variant}/s{seed}"] = score_audit(d, reb)
        d0 = load_preds(mlp_dir, f"{variant}_f*_s0.parquet")
        d1 = load_preds(mlp_dir, f"{variant}_f*_s1.parquet")
        if d0 is not None and d1 is not None:
            ens = E.ensemble_frame(pd.concat([d0, d1], ignore_index=True))
            dd = ens[ens["ts"].isin(reb)]
            out["variants"][f"mlp/{variant}/ensemble"] = evalp.ic_daily(dd, score_col="score", ret_col="r_h20", lag=H - 1)

    tf_dir = ROOT / "out" / "preds_v3_panel_tf" / "h20"
    for seed in (0, 1):
        d = load_preds(tf_dir, f"panel_tf_f*_s{seed}.parquet")
        if d is None:
            continue
        dd = d[d["ts"].isin(reb)]
        out["variants"][f"tf/panel_tf/s{seed}"] = evalp.ic_daily(dd, score_col="score", ret_col="r_h20", lag=H - 1)
    d0 = load_preds(tf_dir, "panel_tf_f*_s0.parquet")
    d1 = load_preds(tf_dir, "panel_tf_f*_s1.parquet")
    if d0 is not None and d1 is not None:
        ens = E.ensemble_frame(pd.concat([d0, d1], ignore_index=True))
        dd = ens[ens["ts"].isin(reb)]
        out["variants"]["tf/panel_tf/ensemble"] = evalp.ic_daily(dd, score_col="score", ret_col="r_h20", lag=H - 1)

    p = ROOT / "reports" / "a2_ic_reb_dates.json"
    p.write_text(json.dumps(E.clean(out), indent=1), encoding="utf-8")
    print("variantes:")
    for k, v in out["variants"].items():
        print(f"{k:28s} IC {v.get('ic'):+.4f} t_hac {v.get('t_hac'):+.2f} n {v.get('n')}")
    print("wrote", p)


if __name__ == "__main__":
    main()
