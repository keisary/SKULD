"""Economic evaluation of SKULD signals: long/short portfolios net of measured spreads.

Outputs reports/econ_{tf}.json and prints a summary table.
Usage: python scripts/econ_eval.py --tf 1d --horizons 1 5 20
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
from skuld.panel import load_panel  # noqa: E402

PRED_DIR = ROOT / "out" / "preds"
REP_DIR = ROOT / "reports"
SPREADS = ROOT / "data" / "spreads.csv"


def load_context(tf: str) -> pd.DataFrame:
    """Per (code, ix): close, sma200 ratio, 12m momentum (252 daily bars / 240 hourly bars)."""
    p = load_panel(tf, columns=["code", "ix", "close"])
    p = p.sort_values(["code", "ix"]).reset_index(drop=True)
    g = p.groupby("code", observed=True)["close"]
    p["sma200"] = g.transform(lambda s: s.rolling(200, min_periods=200).mean())
    look = 252 if tf == "1d" else 240
    p["mom"] = g.transform(lambda s: s / s.shift(look) - 1.0)
    return p


def load_preds(tf: str, h: int, seed: int = 0) -> pd.DataFrame:
    files = sorted((PRED_DIR / tf / f"h{h}").glob(f"f*_s{seed}.parquet"))
    frames = []
    for f in files:
        d = pd.read_parquet(f)
        d["fold"] = f.stem.split("_s")[0]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    return df


def perf(d: pd.DataFrame, w: np.ndarray, h: int, tf: str, name: str, spread_col: str = "spread_bps_med") -> dict:
    """Portfolio performance of weights w on non-overlapping h-bar periods, net of half-spread turnover cost."""
    dd = d[["ts", "code", "ix", "r_h", spread_col]].copy()
    dd["w"] = np.asarray(w, dtype="float64")
    dd = dd[dd["ix"] % h == 0].copy()
    dd = dd.sort_values(["code", "ix"])
    dd["w_prev"] = dd.groupby("code")["w"].shift(1).fillna(0.0)
    dd["turn"] = (dd["w"] - dd["w_prev"]).abs()
    dd["gross"] = dd["w"] * dd["r_h"]
    dd["cost"] = dd["turn"] * 0.5 * dd[spread_col].fillna(dd[spread_col].median()) * 1e-4
    dd["net"] = dd["gross"] - dd["cost"]

    port_net = dd.groupby("ts")["net"].mean().sort_index()
    port_gross = dd.groupby("ts")["gross"].mean().sort_index()
    ppy = (252 if tf == "1d" else 252 * 24) / h
    n = len(port_net)
    mu = float(port_net.mean())
    sd = float(port_net.std(ddof=1)) if n > 2 else float("nan")
    sharpe = mu / sd * np.sqrt(ppy) if sd and sd > 0 else float("nan")
    tstat = mu / (sd / np.sqrt(n)) if sd and sd > 0 else float("nan")
    cum = float(np.expm1(np.log1p(port_net.clip(-0.99, None)).sum()))
    dd_series = port_net.cumsum()
    mdd = float((dd_series - dd_series.cummax()).min())
    out = {
        "name": name, "n_periods": int(n), "ppy": ppy,
        "ann_ret_arith": float(mu * ppy), "ann_vol": float(sd * np.sqrt(ppy)),
        "sharpe": float(sharpe), "tstat": float(tstat),
        "gross_sharpe": float(port_gross.mean() / port_gross.std(ddof=1) * np.sqrt(ppy)) if n > 2 and port_gross.std(ddof=1) > 0 else float("nan"),
        "cum_simple": float(np.expm1(np.log1p(port_net).sum())), "maxdd_log": mdd,
        "avg_turnover": float(dd["turn"].mean()), "avg_abs_w": float(dd["w"].abs().mean()),
        "psr": float(psr(port_net.to_numpy())), "dsr1": float(deflated_sharpe_ratio(port_net.to_numpy(), 1)),
    }
    return out


def eval_signal(df: pd.DataFrame, score: np.ndarray, h: int, tf: str, name: str, thresholds: list[float]) -> list[dict]:
    out = []
    for th in thresholds:
        s = np.asarray(score, dtype="float64")
        w = np.where(np.abs(s) >= th, np.sign(s), 0.0)
        # keep continuous amplitude when |s|<1: use sign for pure L/S; variant with size:
        r = perf(df, w, h, tf, f"{name}_longshort_th{th}")
        out.append(r)
        wc = np.where(np.abs(s) >= th, s, 0.0)
        r2 = perf(df, wc, h, tf, f"{name}_cont_th{th}")
        out.append(r2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="1d", choices=["1d", "1h"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 20])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle", type=int, default=50)
    args = ap.parse_args()

    ctx = load_context(args.tf)
    spreads = pd.read_csv(SPREADS)[["code", "spread_bps_med", "spread_bps_p90"]]
    results: dict = {}

    for h in args.horizons:
        df = load_preds(args.tf, h, args.seed)
        df = df.merge(ctx[["code", "ix", "close", "sma200", "mom"]], on=["code", "ix"], how="left")
        df = df.merge(spreads, on="code", how="left")
        df = df[np.isfinite(df["r_h"].to_numpy("float64")) & df["p_dir"].notna().to_numpy()].reset_index(drop=True)

        rows: list[dict] = []
        thresholds = [0.0, 0.1, 0.2, 0.3]

        # --- baselines
        rows.append(perf(df, np.ones(len(df)), h, args.tf, "baseline_buyhold"))
        sma_long = np.where(df["sma200"].notna() & (df["close"].to_numpy() > df["sma200"].to_numpy()), 1.0, 0.0)
        rows.append(perf(df, sma_long, h, args.tf, "baseline_sma200_long"))
        sma_ls = np.where(df["sma200"].notna(), np.where(df["close"].to_numpy() > df["sma200"].to_numpy(), 1.0, -1.0), 0.0)
        rows.append(perf(df, sma_ls, h, args.tf, "baseline_sma200_ls"))
        tsmom = np.where(df["mom"].notna(), np.sign(df["mom"].to_numpy()), 0.0)
        rows.append(perf(df, tsmom, h, args.tf, "baseline_tsmom_ls"))
        tsmom_long = np.where(tsmom > 0, 1.0, 0.0)
        rows.append(perf(df, tsmom_long, h, args.tf, "baseline_tsmom_long"))

        # --- model signals
        s_dir = 2.0 * df["p_dir"].to_numpy("float64") - 1.0
        rows += eval_signal(df, s_dir, h, args.tf, "dir", thresholds)
        s_tb = (df["p_tb_bull"] - df["p_tb_bear"]).to_numpy("float64")
        rows += eval_signal(df, s_tb, h, args.tf, "tb", thresholds)
        s_mu = np.tanh(df["mu_z"].to_numpy("float64"))
        rows += eval_signal(df, s_mu, h, args.tf, "mu", thresholds)
        s_q = np.sign(df["qz_50"].to_numpy("float64"))
        rows += eval_signal(df, s_q, h, args.tf, "q50", [0.5])

        # --- permutation null for dir_cont_th0.0 (same score distribution, shuffled across rows)
        rng = np.random.default_rng(args.seed + 12345)
        null_sharpes = []
        for _ in range(args.shuffle):
            perm = rng.permutation(s_dir)
            r = perf(df, np.where(np.abs(perm) >= 0.1, perm, 0.0), h, args.tf, "null")
            null_sharpes.append(r["sharpe"])
        null_sharpes = np.array(null_sharpes)
        results[f"h{h}"] = {"rows": rows, "null_dir_th0.1": {"mean": float(np.nanmean(null_sharpes)),
                                                            "p95": float(np.nanquantile(null_sharpes, 0.95))}}
        (REP_DIR / f"econ_{args.tf}.json").write_text(json.dumps(results, indent=1))

        print(f"\n=== {args.tf} h={h}  n_rows={len(df)}")
        tab = pd.DataFrame(rows)[["name", "sharpe", "tstat", "ann_ret_arith", "ann_vol", "maxdd_log", "avg_turnover", "psr", "dsr1"]]
        with pd.option_context("display.width", 220, "display.max_rows", 100):
            print(tab.round(3).to_string(index=False))
        print("null (dir th0.1) mean Sharpe %.3f, p95 %.3f" % (np.nanmean(null_sharpes), np.nanquantile(null_sharpes, 0.95)))

    print("\nwrote", REP_DIR / f"econ_{args.tf}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
