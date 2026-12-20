"""SKULD final cross-sectional strategy — SKULD-CS-MU-BLEND v1 (pre-registered protocol).

Protocol (frozen in docs/DESIGN.md §Final protocol):
  score_i,t   = mean(cross-sectional pct-rank(mu_z h=5), pct-rank(mu_z h=20)) - 0.5   (LightGBM heads)
  smoothed    = EMA per instrument over time, halflife 5 daily observations
  universe    = spread_bps_med <= 15 AND cls in {fx, fx_cross, index, crypto}
  rebalance   = every 5th date of the pooled OOS test calendar (hold 5 bars, h=5 r_h)
  portfolio   = top/bottom 15 % (min 1), inverse-vol weighted within each leg (scale = sigma_t*sqrt(5)),
                each leg gross 0.5 (dollar-neutral, gross 1)
  costs       = sum_i |dw_i| * 0.5 * spread_bps_i * 1e-4 per rebalance
  evaluation  = OOS folds f1..f5 (2016-2026), seed 0 ; seed 1 (if present) reported separately and
                seed-averaged ranks as an ensemble check.

Outputs: reports/final_strategy.json + printed summary.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.metrics import block_bootstrap_ci, deflated_sharpe_ratio, psr  # noqa: E402

PRED_DIR = ROOT / "out" / "preds" / "1d"
SPREADS = ROOT / "data" / "spreads.csv"
OUT = ROOT / "reports" / "final_strategy.json"

ALLOWED_CLASSES = ["fx", "fx_cross", "index", "crypto"]
PPY = 252 / 5  # periods per year (rebalance every 5 daily bars)


def load_seed(seed: int) -> pd.DataFrame:
    parts = {}
    for h in (5, 20):
        frames = []
        for f in sorted((PRED_DIR / f"h{h}").glob(f"f*_s{seed}.parquet")):
            d = pd.read_parquet(f)
            d["fold"] = f.stem.split("_s")[0]
            frames.append(d[["fold", "ts", "code", "cls", "ix", "r_h", "mu_z", "scale"]].rename(columns={"mu_z": f"mu{h}"}))
        parts[h] = pd.concat(frames, ignore_index=True)
    wide = parts[5].merge(parts[20].drop(columns=["cls", "r_h", "scale"]), on=["fold", "ts", "code", "ix"], how="inner")
    return wide


def build_scores(df: pd.DataFrame, seed_val: int = 0) -> pd.DataFrame:
    d = df.copy()
    d["r5"] = d.groupby("ts")["mu5"].rank(pct=True) - 0.5
    d["r20"] = d.groupby("ts")["mu20"].rank(pct=True) - 0.5
    d["score"] = 0.5 * (d["r5"] + d["r20"])
    d = d.sort_values(["code", "ts"])
    d["score_s"] = d.groupby("code")["score"].transform(lambda s: s.ewm(halflife=5, adjust=False).mean())
    return d


def run_portfolio(d: pd.DataFrame, q: float = 0.15, hl: float = 5.0, spread_max: float = 15.0,
                  allowed=ALLOWED_CLASSES, weight_mode: str = "invvol", seed_val: int = 0) -> dict:
    x = d.copy()
    x = x[x["spread_bps_med"] <= spread_max]
    if allowed is not None:
        x = x[x["cls"].isin(allowed)]
    x = x[np.isfinite(x["r_h"]) & np.isfinite(x["score_s"])].copy()
    dates = np.sort(x["ts"].unique())
    x = x[x["ts"].isin(set(dates[::5]))].copy()

    parts = []
    for ts, g in x.groupby("ts"):
        n = len(g)
        if n < 10:
            continue
        k = max(1, int(np.floor(n * q)))
        s = g.sort_values("score_s")
        longs, shorts = s.index[-k:], s.index[:k]
        w = pd.Series(0.0, index=g.index)
        if weight_mode == "invvol":
            for idx, sign in ((longs, 1.0), (shorts, -1.0)):
                iv = 1.0 / np.clip(g.loc[idx, "scale"].to_numpy("float64"), 1e-6, None)
                w.loc[idx] = sign * 0.5 * iv / iv.sum()
        else:
            w.loc[longs] = 0.5 / k
            w.loc[shorts] = -0.5 / k
        parts.append(pd.DataFrame({"ts": ts, "code": g["code"], "fold": g["fold"], "w": w,
                                   "r": g["r_h"], "sp": g["spread_bps_med"]}))
    p = pd.concat(parts, ignore_index=True).sort_values(["code", "ts"])
    p["wp"] = p.groupby("code")["w"].shift(1).fillna(0.0)
    p["turn"] = (p["w"] - p["wp"]).abs()
    p["gross"] = p["w"] * p["r"]
    p["cost"] = p["turn"] * 0.5 * p["sp"] * 1e-4
    p["net"] = p["gross"] - p["cost"]
    port = p.groupby("ts")["net"].sum().sort_index()
    gross_port = p.groupby("ts")["gross"].sum().sort_index()
    n = len(port)
    mu = float(port.mean())
    sd = float(port.std(ddof=1))
    sharpe = mu / sd * np.sqrt(PPY)
    tstat = mu / (sd / np.sqrt(n))
    eq = np.log1p(port).cumsum()
    mdd = float((eq - eq.cummax()).min())

    fold = {}
    for fn in p["fold"].unique():
        idx = np.sort(p[p["fold"] == fn]["ts"].unique())
        ser = port.reindex(idx).dropna()
        fold[str(fn)] = float(ser.mean() / ser.std(ddof=1) * np.sqrt(PPY)) if len(ser) > 5 and ser.std(ddof=1) > 0 else None

    yearly = {str(int(y)): {"ret": float(np.expm1(np.log1p(g).sum())),
                            "sharpe": float(g.mean() / g.std(ddof=1) * np.sqrt(PPY)) if g.std(ddof=1) > 0 else None}
              for y, g in port.groupby(port.index.year)}

    # block bootstrap CI (block = 13 periods ≈ quarter)
    boot = block_bootstrap_ci(port.to_numpy(), stat=lambda a: a.mean() / a.std(ddof=1) * np.sqrt(PPY), block=13, n=1000, seed=7)

    return {
        "n_periods": int(n), "sharpe": float(sharpe), "tstat": float(tstat),
        "ann_ret": float(mu * PPY), "ann_vol": float(sd * np.sqrt(PPY)),
        "gross_sharpe": float(gross_port.mean() / gross_port.std(ddof=1) * np.sqrt(PPY)),
        "turnover": float(p["turn"].sum() / n), "cost_per_period": float(p["cost"].sum() / n),
        "maxdd_log": mdd, "cum": float(np.expm1(np.log1p(port).sum())),
        "psr": float(psr(port.to_numpy())),
        "dsr15": float(deflated_sharpe_ratio(port.to_numpy(), 15)),
        "dsr30": float(deflated_sharpe_ratio(port.to_numpy(), 30)),
        "dsr50": float(deflated_sharpe_ratio(port.to_numpy(), 50)),
        "sharpe_ci95": [float(boot[0]), float(boot[1])],
        "fold_sharpe": fold, "yearly": yearly,
    }, port


def permutation_null(d: pd.DataFrame, n_perm: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    base = d.copy()
    x = base[base["spread_bps_med"] <= 15]
    x = x[x["cls"].isin(ALLOWED_CLASSES)]
    x = x[np.isfinite(x["r_h"]) & np.isfinite(x["score_s"])].copy()
    dates = np.sort(x["ts"].unique())
    x = x[x["ts"].isin(set(dates[::5]))].copy()
    sharpes = []
    for i in range(n_perm):
        y = x.copy()
        y["score_s"] = y.groupby("ts")["score_s"].transform(lambda s: rng.permutation(s.to_numpy()))
        r = _quick_sharpe(y, q=0.15)
        if np.isfinite(r):
            sharpes.append(r)
    sharpes = np.array(sharpes)
    return {"n": int(len(sharpes)), "mean": float(sharpes.mean()), "p95": float(np.quantile(sharpes, 0.95)),
            "max": float(sharpes.max())}


def _quick_sharpe(x: pd.DataFrame, q: float = 0.15) -> float:
    parts = []
    for ts, g in x.groupby("ts"):
        n = len(g)
        if n < 10:
            continue
        k = max(1, int(np.floor(n * q)))
        s = g.sort_values("score_s")
        w = pd.Series(0.0, index=g.index)
        for idx, sign in ((s.index[-k:], 1.0), (s.index[:k], -1.0)):
            iv = 1.0 / np.clip(g.loc[idx, "scale"].to_numpy("float64"), 1e-6, None)
            w.loc[idx] = sign * 0.5 * iv / iv.sum()
        parts.append(pd.DataFrame({"ts": ts, "code": g["code"], "w": w, "r": g["r_h"], "sp": g["spread_bps_med"]}))
    p = pd.concat(parts, ignore_index=True).sort_values(["code", "ts"])
    p["wp"] = p.groupby("code")["w"].shift(1).fillna(0.0)
    p["turn"] = (p["w"] - p["wp"]).abs()
    p["net"] = p["w"] * p["r"] - p["turn"] * 0.5 * p["sp"] * 1e-4
    port = p.groupby("ts")["net"].sum().sort_index()
    sd = port.std(ddof=1)
    return float(port.mean() / sd * np.sqrt(PPY)) if sd > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = ap.parse_args()
    spreads = pd.read_csv(SPREADS)[["code", "spread_bps_med"]]
    out = {"protocol": "SKULD-CS-MU-BLEND v1", "generated": pd.Timestamp.utcnow().isoformat()}
    for seed in args.seeds:
        try:
            df = load_seed(seed).merge(spreads, on="code", how="left")
        except Exception as e:
            print("seed", seed, "not available:", e)
            continue
        d = build_scores(df)
        res, port = run_portfolio(d, seed_val=seed)
        out[f"seed{seed}"] = res
        print(f"\n=== seed {seed}: Sharpe {res['sharpe']:+.3f} t={res['tstat']:+.2f} ann {res['ann_ret']*100:+.2f}% "
              f"vol {res['ann_vol']*100:.1f}% turn {res['turnover']:.2f} maxDD {res['maxdd_log']*100:.1f}% "
              f"PSR {res['psr']:.3f} DSR15/30/50 {res['dsr15']:.3f}/{res['dsr30']:.3f}/{res['dsr50']:.3f} "
              f"CI95 [{res['sharpe_ci95'][0]:+.2f},{res['sharpe_ci95'][1]:+.2f}] cum {res['cum']*100:+.0f}%")
        print("  folds:", {k: round(v, 2) if v is not None else None for k, v in res["fold_sharpe"].items()})
        print("  yearly:", {k: f"{v['ret']*100:+.1f}%" for k, v in res["yearly"].items()})

    # ensemble of seeds (average rank scores) when >1 seed available
    if len(args.seeds) > 1 and all(f"seed{s}" in out for s in args.seeds):
        merged = None
        for seed in args.seeds:
            df = load_seed(seed).merge(spreads, on="code", how="left")
            d = build_scores(df)
            d = d[["fold", "ts", "code", "cls", "ix", "r_h", "scale", "spread_bps_med", "score_s"]].rename(columns={"score_s": f"s{seed}"})
            merged = d if merged is None else merged.merge(d.drop(columns=["r_h", "scale", "spread_bps_med", "cls"]),
                                                            on=["fold", "ts", "code", "ix"], how="inner")
        merged["score_s"] = merged[[f"s{s}" for s in args.seeds]].mean(axis=1)
        res, _ = run_portfolio(merged)
        out["ensemble"] = res
        print(f"\n=== ensemble seeds {args.seeds}: Sharpe {res['sharpe']:+.3f} t={res['tstat']:+.2f} "
              f"DSR30 {res['dsr30']:.3f} fold", {k: round(v, 2) if v is not None else None for k, v in res["fold_sharpe"].items()})

    # permutation null (seed 0 scores)
    df0 = load_seed(args.seeds[0]).merge(spreads, on="code", how="left")
    d0 = build_scores(df0)
    null = permutation_null(d0, n_perm=100, seed=0)
    out["permutation_null"] = null
    print("\nnull (100 permutations, same weights/turnover): mean Sharpe %.3f, p95 %.3f, max %.3f" %
          (null["mean"], null["p95"], null["max"]))

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
