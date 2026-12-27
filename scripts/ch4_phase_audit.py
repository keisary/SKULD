"""Audit beta_neutral — distribution des 20 phases (k=0..19) pour A1, D70 et D70 beta_neutral.

Pour chaque phase k : rebalancement dates[k::20][:-1], harnais standard (portefeuille invvol ou beta_neutral),
métriques : SR, alpha t vs EW, bêta vs sp500 (USA500). Sortie reports/ch4_phase_audit.json.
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
import exp_v3_panel_mlp as E  # noqa: E402
from skuld import evalp  # noqa: E402
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CLASS_OF_V3, CODES_V3  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
H = 20
Q = 0.15


def stats(vals):
    a = np.asarray(vals, dtype=float)
    return {"min": float(np.min(a)), "p25": float(np.percentile(a, 25)), "median": float(np.median(a)),
            "mean": float(np.mean(a)), "p75": float(np.percentile(a, 75)), "max": float(np.max(a)),
            "std": float(np.std(a, ddof=1)), "n_positive": int((a > 0).sum()), "n": int(len(a)),
            "pct_positive": float((a > 0).mean() * 100)}


def main() -> int:
    dates, spreads, df = C0.load_aux()
    m = C0.load_scores()
    m = m.merge(df[["ts", "code", "beta_60"]].rename(columns={"beta_60": "beta"}), on=["ts", "code"], how="left")
    m["cls"] = m["code"].map(CLASS_OF_V3)

    out = {"meta": {"h": H, "q": Q, "n_phases": 20}, "portfolios": {}}
    for pname, col, variant in (("A1", "T", "base"), ("D70", "D70", "base"), ("D70_beta_neutral", "D70", "beta_neutral")):
        srs, ats, bs, bts = [], [], [], []
        per = {}
        for k in range(20):
            reb = dates[k::H][:-1]
            pret = evalp.period_returns(C0.PD, CODES_V3, reb)
            sp500 = pret[pret["code"] == "USA500.IDX-USD"].set_index("ts")["ret_simple"].astype(float)
            sc = m[m["ts"].isin(set(reb))].copy()
            sc = sc[np.isfinite(sc[col]) & np.isfinite(sc["scale"]) & (sc["scale"] > 0)]
            sc["score"] = sc[col].astype("float64")
            sc = sc[["ts", "code", "score", "scale", "beta"]].reset_index(drop=True)
            w = evalp.build_weights(sc, q=Q, weight_mode=("beta_neutral" if variant == "beta_neutral" else "invvol"),
                                    min_names=10, scale_col="scale", beta_col="beta", beta_clip=0.1)
            pnl, det = evalp._pnl_from_weights(w, pret, spreads, cost_mult=1.0)
            st = evalp.summarize(pnl, det, h=H)
            bench, _ = evalp.ew_benchmark(sc[["ts", "code"]], pret, spreads=spreads, cost_mult=1.0)
            diag = evalp.regression_diagnostics(pnl, bench, h=H)
            r = pd.concat([pnl.rename("y"), sp500.reindex(pnl.index).rename("x")], axis=1).dropna()
            rr = evalp.hac_ols(r["y"].to_numpy(), r["x"].to_numpy(), lag=H - 1) if len(r) > 10 else {}
            per[k] = {"sharpe": st.get("sharpe"), "alpha_t": diag.get("t_alpha"), "beta_ew": diag.get("beta"),
                      "beta_sp500": rr.get("beta"), "t_beta_sp500": rr.get("t_beta"), "n": st.get("n_periods")}
            srs.append(st.get("sharpe")); ats.append(diag.get("t_alpha")); bs.append(rr.get("beta")); bts.append(rr.get("t_beta"))
        out["portfolios"][pname] = {"sharpe": stats(srs), "alpha_t_mean": float(np.nanmean(ats)),
                                    "alpha_t_median": float(np.nanmedian(ats)),
                                    "beta_sp500_mean": float(np.nanmean(bs)),
                                    "t_beta_sp500_mean": float(np.nanmean(bts)),
                                    "per_phase": per}
        print(pname, json.dumps({k: round(v, 3) for k, v in out["portfolios"][pname]["sharpe"].items()}),
              "alpha_t_mean %.2f beta_sp500_mean %.3f" % (np.nanmean(ats), np.nanmean(bs)), flush=True)
    (ROOT / "reports" / "ch4_phase_audit.json").write_text(json.dumps(E.clean(out), indent=1), encoding="utf-8")
    print("wrote reports/ch4_phase_audit.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
