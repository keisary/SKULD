"""Robustness checks for the wave-C beta+class-neutral portfolios (P1 = CS score, P3 = v0 score).

Checks (all declared in advance; none is a new "attempt" to cherry-pick):
  1. permutation null: shuffle the score within each date, rebuild the projected weights, same costs
     (100 draws) -> null mean / p95 / max Sharpe vs observed;
  2. cost stress: cost_mult 1 / 2 / 3;
  3. one-at-a-time sensitivity around the base config (h=5, q=0.15, hl=5, beta lookback=250,
     clip=0.10): q in {0.10, 0.20}, hl in {2, 10}, h in {10, 20}, lookback in {120, 500},
     clip in {0.05, 0.25};
  4. seed 1 and seeds-{0,1} ensemble for the v0 score (P3 only: the v2 CS preds exist for seed 0);
  5. class attribution of the P&L (mean contribution and share by asset class);
  6. concentration: median and max over dates of max |w|.

Writes reports/robustness_portfolio_v2.json and prints a table.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld import evalp  # noqa: E402
from skuld.panel import load_panel  # noqa: E402

N_TRIALS = 183
SR_SD_EMP = 0.0454
BASE = {"h": 5, "q": 0.15, "hl": 5.0, "lookback": 250, "clip": 0.10, "cost_mult": 1.0}


def _load_mod():
    spec = importlib.util.spec_from_file_location("exp_portfolio_v2", ROOT / "scripts" / "exp_portfolio_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_preds(pred_dir: Path, h: int, seed: int, cols: list[str]) -> pd.DataFrame | None:
    files = sorted((pred_dir / f"h{h}").glob(f"f*_s{seed}.parquet"))
    if not files:
        return None
    frames = []
    for f in files:
        d = pd.read_parquet(f, columns=cols)
        d["fold"] = f.stem.split("_s")[0]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def build_frame(root: Path, seed: int = 0) -> pd.DataFrame:
    """Daily wide frame with ref mu_z (seed) and v2 CS scores (seed 0 only) + panel factors."""
    ref = root / "out" / "preds" / "1d"
    v2 = root / "out" / "preds_v2" / "1d"
    a5 = _load_preds(ref, 5, seed, ["ts", "code", "cls", "ix", "scale", "mu_z"]).rename(columns={"mu_z": "mu5"})
    a20 = _load_preds(ref, 20, seed, ["ts", "code", "ix", "mu_z"]).rename(columns={"mu_z": "mu20"})
    d = a5.merge(a20[["fold", "ts", "code", "mu20"]], on=["fold", "ts", "code"], how="inner")
    b5 = _load_preds(v2, 5, 0, ["ts", "code", "ix", "mu_z_cs", "p_dir_cs"]) if seed == 0 else None
    b20 = _load_preds(v2, 20, 0, ["ts", "code", "ix", "mu_z_cs", "p_dir_cs"]) if seed == 0 else None
    if b5 is not None and b20 is not None:
        b5 = b5.rename(columns={"mu_z_cs": "cs5", "p_dir_cs": "pcs5"})
        b20 = b20.rename(columns={"mu_z_cs": "cs20", "p_dir_cs": "pcs20"})
        d = d.merge(b5[["fold", "ts", "code", "cs5", "pcs5"]], on=["fold", "ts", "code"], how="inner")
        d = d.merge(b20[["fold", "ts", "code", "cs20", "pcs20"]], on=["fold", "ts", "code"], how="inner")
    p = load_panel("1d", columns=["ts", "code", "ret_5", "ret_20", "ret_60"])
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    d["ts"] = pd.to_datetime(d["ts"], utc=True).dt.as_unit("ns")
    d = d.merge(p, on=["ts", "code"], how="left")
    return d.sort_values(["code", "ts"]).reset_index(drop=True)


def add_scores(d: pd.DataFrame, hl: float) -> pd.DataFrame:
    by = d.groupby("ts", observed=True)
    r = lambda col: by[col].rank(pct=True) - 0.5  # noqa: E731
    raw = {"v0": 0.5 * (r("mu5") + r("mu20"))}
    if "cs5" in d.columns:
        raw["cs"] = 0.5 * (r("cs5") + r("cs20"))
        raw["dir_cs"] = 0.5 * (r("pcs5") + r("pcs20"))
    for name, s in raw.items():
        d[f"raw_{name}"] = s.astype("float64")
        d[f"score_{name}"] = evalp.ema_by_code(d, f"raw_{name}", hl)
    return d


class Runner:
    def __init__(self, root: Path, codes: list[str], spreads: pd.Series, panel_dir: Path, rets, mkt):
        self.root = root
        self.codes = codes
        self.spreads = spreads
        self.panel_dir = panel_dir
        self.rets = rets
        self.mkt = mkt
        self._pret: dict[int, pd.DataFrame] = {}
        self._betas: dict[tuple, pd.DataFrame] = {}

    def pret(self, h: int) -> pd.DataFrame:
        if h not in self._pret:
            dates = evalp.weekday_dates(self.d["ts"])
            reb = evalp.rebalance_dates(dates, h)
            self._pret[h] = (reb, evalp.period_returns(self.panel_dir, self.codes, reb))
        return self._pret[h]

    def betas(self, h: int, lookback: int, clip: float) -> pd.DataFrame:
        key = (h, lookback, clip)
        if key not in self._betas:
            reb, _ = self.pret(h)
            self._betas[key] = evalp.estimate_daily_betas(self.panel_dir, self.codes, reb, lookback=lookback,
                                                          min_obs=60, beta_clip=clip, rets=self.rets, mkt=self.mkt)
        return self._betas[key]

    def run(self, d: pd.DataFrame, mode: str, name: str, h=5, q=0.15, hl=5.0, lookback=250, clip=0.10,
            cost_mult=1.0, perm_seed: int | None = None, full: bool = True):
        x = d[d["code"].isin(self.codes)].copy()
        x["score"] = x[f"score_{name}"] if hl == BASE["hl"] else evalp.ema_by_code(x, f"raw_{name}", hl)
        x = x[np.isfinite(x["score"].to_numpy(dtype=float))].copy()
        self.d = x
        reb, pret = self.pret(h)
        xr = x[x["ts"].isin(set(reb))].copy()
        if perm_seed is not None:
            rng = np.random.default_rng(perm_seed)
            xr["score"] = xr.groupby("ts", observed=True)["score"].transform(lambda s: rng.permutation(s.to_numpy()))
        w = _MOD.weights_projected(xr, "score", self.betas(h, lookback, clip), mode, q=q)
        pnl, detail = evalp.run_weight_portfolio(w, pret, spreads=self.spreads, cost_mult=cost_mult)
        if not full:
            sd = float(pnl.std(ddof=1))
            return {"sharpe": float(pnl.mean() / sd * np.sqrt(252.0 / h)) if sd > 0 else float("nan"), "n": int(len(pnl))}
        stats = evalp.summarize(pnl, detail, h=h, n_trials=N_TRIALS, sr_sd=SR_SD_EMP)
        bpnl, bdet = evalp.ew_benchmark(xr[["ts", "code"]], pret, spreads=self.spreads, cost_mult=cost_mult)
        diag = evalp.regression_diagnostics(pnl, bpnl, h=h)
        hr = diag.get("hedged_rolling", {})
        wd = w.merge(self.betas(h, lookback, clip), on=["ts", "code"], how="left")
        wd["beta"] = wd["beta"].fillna(1.0)
        cls_map = x.drop_duplicates("code").set_index("code")["cls"].to_dict()
        wd["cls"] = wd["code"].map(cls_map)
        wd = wd.merge(pret[["ts", "code", "ret_simple"]], on=["ts", "code"], how="inner")
        wd["contrib"] = wd["w"] * wd["ret_simple"]
        maxw = w.assign(aw=w["w"].abs()).groupby("ts")["aw"].max()
        return {
            "sharpe": stats.get("sharpe"), "t_hac": stats.get("t_hac"), "ann_ret": stats.get("ann_ret"),
            "ann_vol": stats.get("ann_vol"), "maxdd": stats.get("maxdd"), "turnover": stats.get("turnover"),
            "dsr_counted": stats.get("dsr_counted"), "dsr_counted_emp": stats.get("dsr_counted_emp"),
            "sharpe_ci95": stats.get("sharpe_ci95"), "fold_sharpe": stats.get("fold_sharpe"),
            "beta": diag.get("beta"), "t_beta": diag.get("t_beta"), "alpha": diag.get("alpha"),
            "t_alpha": diag.get("t_alpha"), "hedged_rolling_sharpe": hr.get("sharpe"),
            "hedged_rolling_t": hr.get("t_hac"), "n_periods": stats.get("n_periods"),
            "median_max_abs_w": float(maxw.median()), "p99_max_abs_w": float(maxw.quantile(0.99)),
            "max_max_abs_w": float(maxw.max()),
            "class_contrib_mean": wd.groupby("cls")["contrib"].mean().round(8).to_dict(),
            "class_contrib_share": (wd.groupby("cls")["contrib"].sum() / wd["contrib"].sum()).round(3).to_dict(),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD")
    ap.add_argument("--perms", type=int, default=100)
    ap.add_argument("--seed1", action="store_true", help="also run seed-1 / ensemble checks for v0 (P3)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    root = Path(args.root)
    sp = pd.read_csv(root / "data" / "spreads_pre2016.csv")
    u = sp.loc[sp["spread_bps_med"] <= 15.0]
    codes = sorted(u["code"].unique())
    spreads = sp.set_index("code")["spread_bps_med"]

    lenpan = root / "data" / "panel" / "1d"
    rets, mkt = evalp.daily_market_returns(lenpan)

    d0 = add_scores(build_frame(root, 0), BASE["hl"])
    R = Runner(root, codes, spreads, lenpan, rets, mkt)
    out: dict = {"meta": {"base": BASE, "n_trials": N_TRIALS, "perms": args.perms, "universe": len(codes),
                          "variants": {"P1": ["cs", "proj_beta_cls"], "P3": ["v0", "proj_beta_cls"]}},
                 "runs": {}, "null": {}, "sensitivity": {}}

    for vid, (name, mode) in (("P1", ("cs", "proj_beta_cls")), ("P3", ("v0", "proj_beta_cls"))):
        base = R.run(d0, mode, name)
        out["runs"][vid] = {"base": base}
        # cost stress
        out["runs"][vid]["cost_x2"] = R.run(d0, mode, name, cost_mult=2.0)
        out["runs"][vid]["cost_x3"] = R.run(d0, mode, name, cost_mult=3.0)
        # one-at-a-time sensitivity
        sens = {}
        for key, vals in (("q", [0.10, 0.20]), ("hl", [2.0, 10.0]), ("h", [10, 20]),
                          ("lookback", [120, 500]), ("clip", [0.05, 0.25])):
            for v in vals:
                kw = dict(BASE)
                kw[key] = v
                r = R.run(d0, mode, name, h=kw["h"], q=kw["q"], hl=kw["hl"], lookback=kw["lookback"], clip=kw["clip"])
                sens[f"{key}={v}"] = {k: r.get(k) for k in ("sharpe", "t_hac", "alpha", "t_alpha", "beta",
                                                              "hedged_rolling_sharpe", "ann_ret", "maxdd", "turnover")}
        out["sensitivity"][vid] = sens
        # permutation null
        nulls = []
        for i in range(args.perms):
            r = R.run(d0, mode, name, perm_seed=1000 + i, full=False)
            if np.isfinite(r["sharpe"]):
                nulls.append(r["sharpe"])
        arr = np.asarray(nulls)
        out["null"][vid] = {"n": int(arr.size), "mean": float(arr.mean()), "sd": float(arr.std(ddof=1)),
                            "p95": float(np.quantile(arr, 0.95)), "max": float(arr.max()),
                            "obs": base["sharpe"]}
        print(f"{vid} base SR {base['sharpe']:+.3f} | null mean {arr.mean():+.3f} p95 {np.quantile(arr, 0.95):+.3f} max {arr.max():+.3f}")

    # seed 1 and ensemble for v0 (P3)
    if args.seed1:
        d1 = add_scores(build_frame(root, 1), BASE["hl"])
        out["runs"]["P3"]["seed1"] = R.run(d1, "proj_beta_cls", "v0")
        # ensemble: average of the two seeds' EMA scores
        key_cols = ["ts", "code"]
        e = d0[["ts", "code", "cls", "scale", "raw_v0"]].rename(columns={"raw_v0": "a"}).merge(
            d1[["ts", "code", "raw_v0"]].rename(columns={"raw_v0": "b"}), on=key_cols, how="inner")
        e["raw_v0"] = 0.5 * (e["a"] + e["b"])
        e["score_v0"] = evalp.ema_by_code(e, "raw_v0", BASE["hl"])
        e["_"] = 0  # noqa
        # restrict frames to same keys as d0
        out["runs"]["P3"]["ensemble"] = R.run(e, "proj_beta_cls", "v0")

    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "robustness_portfolio_v2.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str))
    print("wrote", outp, f"({out['_elapsed_s']}s)")
    return 0


_MOD = _load_mod()

if __name__ == "__main__":
    raise SystemExit(main())
