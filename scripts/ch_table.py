"""Table comparative finale — sp500 R², index_net par variante (roll20).

Lit les prédictions OOF de chaque variante (ensembles 5 seeds), reconstruit le portefeuille ::20
et régresse le PnL sur le rendement de période de USA500.IDX-USD (HAC lag 19) → corr, β, t, R².
Écrit reports/ch_all_variants_table.json.
"""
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

import ch0_diag as C0  # noqa: E402
import ch_eval as CE  # noqa: E402
import exp_v3_panel_mlp as E  # noqa: E402
from skuld import evalp  # noqa: E402
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CLASS_OF_V3, CODES_V3  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
H = 20
Q = 0.15

VARIANTS = {
    "A1": ("dir", "out/night2_A1", "score"),
    "T64": ("dir", "out/ch1_T64", "score"),
    "T65": ("dir", "out/ch1_spec_l31/h20", "spec"),
    "T66": ("dir", "out/ch1_spec_l15/h20", "spec"),
    "T68": ("dir", "out/ch2_T68", "score"),
    "T69": ("dir", "out/ch2_T69", "score"),
    "T70": ("dir", "out/ch2_T70", "score"),
    "S_old": ("dir", "out/preds_v3_spec_s0/h20", "spec"),
    "T67": ("hyb", "out/ch1_T64", "out/ch1_spec_l15/h20", 0.7),
    "D70": ("hyb", "out/night2_A1", "out/preds_v3_spec_s0/h20", 0.7),
    "T71b": ("hyb", "out/ch2_T68", "out/preds_v3_spec_s0/h20", 0.7),
}


def score_frame(spec, dates, spreads):
    kind = spec[0]
    if kind == "dir":
        _, d, col = spec
        m = CE.load_ensemble(ROOT / d, col)
    else:
        _, td, sd, wt = spec
        t = CE.load_ensemble(ROOT / td)[["ts", "code", "score", "r_h20", "scale", "cls"]].rename(columns={"score": "T"})
        s = CE.load_ensemble(ROOT / sd, "spec")[["ts", "code", "score"]].rename(columns={"score": "S"})
        m = t.merge(s, on=["ts", "code"], how="inner")
        m["score"] = wt * m["T"] + (1 - wt) * m["S"]
    return m


def main() -> int:
    dates, spreads, df = C0.load_aux()
    reb = evalp.rebalance_dates(dates, H)[:-1]
    pret = evalp.period_returns(C0.PD, CODES_V3, reb)
    sp500 = pret[pret["code"] == "USA500.IDX-USD"].set_index("ts")["ret_simple"].astype(float)

    out = {}
    for name, spec in VARIANTS.items():
        m = score_frame(spec, dates, spreads)
        m = m.merge(df[["ts", "code", "beta_60"]].rename(columns={"beta_60": "beta"}), on=["ts", "code"], how="left")
        sc = m[m["ts"].isin(set(reb))].copy()
        sc = sc[np.isfinite(sc["score"]) & np.isfinite(sc["scale"]) & (sc["scale"] > 0)]
        sc = sc[["ts", "code", "score", "scale"]].reset_index(drop=True)
        w = evalp.build_weights(sc, q=Q, weight_mode="invvol", min_names=10, scale_col="scale")
        pnl, det = evalp._pnl_from_weights(w, pret, spreads, cost_mult=1.0)
        det["cls"] = det["code"].map(CLASS_OF_V3)
        net_cls = det.groupby(["ts", "cls"])["w"].sum().unstack(fill_value=0.0).mean()
        r = pd.concat([pnl.rename("y"), sp500.reindex(pnl.index).rename("x")], axis=1).dropna()
        rr = evalp.hac_ols(r["y"].to_numpy(), r["x"].to_numpy(), lag=H - 1) if len(r) > 10 else {}
        out[name] = {"sp500_corr": float(r["y"].corr(r["x"])) if len(r) > 10 else None,
                     "sp500_beta": float(rr.get("beta", np.nan)), "sp500_t": float(rr.get("t_beta", np.nan)),
                     "sp500_r2": float(rr.get("r2", np.nan)),
                     "index_net": float(net_cls.get("index", np.nan)),
                     "fx_net": float(net_cls.get("fx", np.nan)),
                     "metal_net": float(net_cls.get("metal", np.nan)),
                     "sharpe": float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(252 / H))}
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[name].items()}, flush=True)
    (ROOT / "reports" / "ch_all_variants_table.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote reports/ch_all_variants_table.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
