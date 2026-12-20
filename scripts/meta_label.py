"""Meta-labeling of SKULD primary rules (SMA200, TSMOM) on daily bars.

Primary rules (long/short):
  sma200 : primary_sign = +1 if close > SMA200 else -1 (SMA200 = 200-bar rolling mean)
  tsmom  : primary_sign = sign(close_t / close_{t-252} - 1)
Meta label: y = 1 if (primary_sign * r_h - cost) > 0 else 0,
cost = 0.5 * spread_bps_med * 1e-4 (round-trip spread cost per trade).
Features: FEATURE_COLS + CS_FEATURES (add_cs_features) + categorical code/cls.
Model: LightGBM binary classifier; inner chronological validation = last 15 % of train.

Outputs:
  out/meta/{tf}/h{h}/{fold}_s{seed}.parquet
      columns: rule, fold, ts, code, cls, ix, p_meta, primary_sign, r_h, spread_bps_med
      (both rules are stacked in the same file; `rule` disambiguates the primary rule)
  reports/meta_label_{tf}.json

Usage:
  python scripts/meta_label.py --tf 1d --horizons 1 5 20 --workers 2 --n-jobs 3
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.features import FEATURE_COLS  # noqa: E402
from skuld.features_cs import CS_FEATURES, add_cs_features  # noqa: E402
from skuld.metrics import psr  # noqa: E402
from skuld.models.common import make_X  # noqa: E402
from skuld.splits import FOLDS, inner_val_split, split_panel  # noqa: E402

warnings.filterwarnings("ignore")

RULES: tuple[str, ...] = ("sma200", "tsmom")
SMA_WINDOW = 200
TSMOM_LOOKBACK_1D = 252

# Same LightGBM settings as scripts/run_heads.py (binary head).
PARAMS = dict(
    num_leaves=63,
    learning_rate=0.05,
    n_estimators=600,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)

_PANEL_CACHE: dict = {}


# ----------------------------------------------------------------------------- data
def load_frames(panel_dir: Path, tf: str, columns: list[str]) -> pd.DataFrame:
    """Concatenate every per-instrument panel partition of one timeframe."""
    files = sorted(p for p in (panel_dir / tf).glob("*.parquet") if not p.name.startswith("_"))
    if not files:
        raise FileNotFoundError(f"no panel parquet files in {panel_dir / tf}")
    parts = [pd.read_parquet(p, columns=columns) for p in files]
    return pd.concat(parts, ignore_index=True)


def compute_primary_signals(df: pd.DataFrame, tf: str = "1d") -> pd.DataFrame:
    """Add `primary_sign_sma200` and `primary_sign_tsmom` (0 where the lookback is undefined).

    Strictly causal: row t only uses closes up to and including t.
    """
    out = df.sort_values(["code", "ix"]).copy()
    g = out.groupby("code", observed=True)["close"]
    sma200 = g.transform(lambda s: s.rolling(SMA_WINDOW, min_periods=SMA_WINDOW).mean())
    look = TSMOM_LOOKBACK_1D if tf == "1d" else 240
    mom = g.transform(lambda s: s / s.shift(look) - 1.0)
    out["primary_sign_sma200"] = np.where(
        sma200.notna().to_numpy(), np.where(out["close"].to_numpy() > sma200.to_numpy(), 1, -1), 0
    ).astype("int8")
    m = mom.to_numpy("float64")
    out["primary_sign_tsmom"] = np.where(np.isfinite(m) & (m != 0.0), np.sign(m), 0).astype("int8")
    return out


def meta_cost(spread_bps) -> np.ndarray:
    """Round-trip spread cost per trade in return units: 0.5 * spread_bps * 1e-4."""
    return 0.5 * np.asarray(spread_bps, dtype="float64") * 1e-4


def meta_labels(primary_sign, r_h, spread_bps) -> np.ndarray:
    """y = 1 if (primary_sign * r_h - cost) > 0 else 0; NaN where inputs are invalid."""
    sign = np.asarray(primary_sign, dtype="float64")
    r = np.asarray(r_h, dtype="float64")
    cost = np.broadcast_to(meta_cost(spread_bps), sign.shape).astype("float64")
    valid = np.isfinite(sign) & (sign != 0) & np.isfinite(r) & np.isfinite(cost)
    y = np.full(sign.shape, np.nan, dtype="float64")
    y[valid] = ((sign[valid] * r[valid] - cost[valid]) > 0).astype("float64")
    return y


def build_meta_split(train: pd.DataFrame, test: pd.DataFrame, h: int, rule: str,
                     spread_col: str = "spread_bps_med") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach the meta label y to train/test for one primary rule and horizon."""
    sign_col = f"primary_sign_{rule}"
    rcol = f"r_h{h}"
    y_tr = meta_labels(train[sign_col].to_numpy(), train[rcol].to_numpy(), train[spread_col].to_numpy())
    v_tr = np.isfinite(y_tr)
    tr = train.loc[v_tr].copy()
    tr["y"] = y_tr[v_tr].astype("int8")
    y_te = meta_labels(test[sign_col].to_numpy(), test[rcol].to_numpy(), test[spread_col].to_numpy())
    v_te = np.isfinite(y_te)
    te = test.loc[v_te].copy()
    te["y"] = y_te[v_te].astype("int8")
    return tr, te


def get_panel(panel_dir, tf: str, horizons: list[int], spreads_path) -> pd.DataFrame:
    """Load panel + CS features + primary signals + spreads, cached per worker process."""
    key = (str(panel_dir), tf, tuple(horizons), str(spreads_path))
    if key in _PANEL_CACHE:
        return _PANEL_CACHE[key]
    cols = ["ts", "code", "cls", "ix", "close"] + list(FEATURE_COLS) + [f"r_h{h}" for h in horizons]
    df = load_frames(Path(panel_dir), tf, cols)
    df["code"] = df["code"].astype(str)
    df["cls"] = df["cls"].astype(str)
    df = compute_primary_signals(df, tf)
    df = add_cs_features(df)
    spreads = pd.read_csv(spreads_path)
    sp = spreads.set_index("code")["spread_bps_med"].astype("float64")
    df["spread_bps_med"] = df["code"].map(sp).astype("float64")
    df["spread_bps_med"] = df["spread_bps_med"].fillna(float(sp.median()))
    df["code"] = df["code"].astype("category")
    df["cls"] = df["cls"].astype("category")
    df = df.reset_index(drop=True)
    _PANEL_CACHE[key] = df
    return df


# ----------------------------------------------------------------------------- training
def run_task(args: tuple) -> list[dict]:
    (tf, horizons, h, fold_name, seed, n_jobs, n_estimators, early_stopping,
     panel_dir, spreads_path, out_dir, rules) = args
    import lightgbm as lgb

    t0 = time.time()
    fold = next(f for f in FOLDS[tf] if f.name == fold_name)
    panel = get_panel(panel_dir, tf, horizons, spreads_path)
    train_raw, test_raw = split_panel(panel, fold, h)

    records: list[dict] = []
    frames: list[pd.DataFrame] = []
    for rule in rules:
        tr, te = build_meta_split(train_raw, test_raw, h, rule)
        if len(tr) == 0 or len(te) == 0:
            records.append({"tf": tf, "h": h, "fold": fold_name, "rule": rule,
                            "status": "empty", "n_train": int(len(tr)), "n_test": int(len(te))})
            continue
        fit, val = inner_val_split(tr, 0.15)
        if len(val) == 0 or len(fit) == 0:
            fit, val = tr, tr
        params = dict(PARAMS, objective="binary", random_state=seed, n_jobs=n_jobs,
                      n_estimators=n_estimators)
        clf = lgb.LGBMClassifier(**params)
        callbacks = [lgb.log_evaluation(0)]
        if early_stopping > 0:
            callbacks.insert(0, lgb.early_stopping(early_stopping, verbose=False))
        clf.fit(
            make_X(fit), fit["y"].to_numpy("int8"),
            eval_set=[(make_X(val), val["y"].to_numpy("int8"))],
            eval_metric="binary_logloss", callbacks=callbacks,
        )
        proba = clf.predict_proba(make_X(te))
        if proba.shape[1] == 2:
            p = proba[:, 1].astype("float64")
        else:  # degenerate single-class fit
            p = np.full(len(te), float(clf.classes_[0]), dtype="float64")

        try:
            from sklearn.metrics import roc_auc_score
            te_y = te["y"].to_numpy("int8")
            auc = float(roc_auc_score(te_y, p)) if np.unique(te_y).size == 2 else float("nan")
        except Exception:
            auc = float("nan")

        te = te.reset_index(drop=True)
        out = pd.DataFrame({
            "rule": rule,
            "fold": fold.name,
            "ts": pd.to_datetime(te["ts"], utc=True),
            "code": te["code"].astype(str),
            "cls": te["cls"].astype(str),
            "ix": te["ix"].to_numpy("int32"),
            "p_meta": p,
            "primary_sign": te[f"primary_sign_{rule}"].to_numpy("int8"),
            "r_h": te[f"r_h{h}"].to_numpy("float64"),
            "spread_bps_med": te["spread_bps_med"].to_numpy("float64"),
        })
        frames.append(out)
        best_iter = int(getattr(clf, "best_iteration_", 0) or 0)
        records.append({
            "tf": tf, "h": h, "fold": fold_name, "rule": rule, "status": "ok",
            "n_train": int(len(tr)), "n_val": int(len(val)), "n_test": int(len(te)),
            "label_rate_train": float(tr["y"].mean()), "label_rate_test": float(te["y"].mean()),
            "auc_test": auc, "best_iteration": best_iter,
            "elapsed_s": round(time.time() - t0, 1),
        })

    out_path = Path(out_dir) / tf / f"h{h}" / f"{fold.name}_s{seed}.parquet"
    if frames:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames, ignore_index=True).to_parquet(out_path, index=False)
    return records


# ----------------------------------------------------------------------------- evaluation
def _sharpe(x, ppy: float) -> float:
    x = np.asarray(x, dtype="float64")
    n = x.size
    if n < 3:
        return float("nan")
    sd = float(np.std(x, ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        return float("nan")
    return float(np.mean(x) / sd * np.sqrt(ppy))


def _variant_weights(r: pd.DataFrame, kind: str, param: float) -> np.ndarray:
    """Portfolio weights for one variant on rebalance rows r (one row per ts x code)."""
    sign = r["primary_sign"].to_numpy("float64")
    p = r["p_meta"].to_numpy("float64")
    ts = r["ts"].to_numpy()
    n_rows = r.groupby("ts")["p_meta"].transform("size").to_numpy("float64")
    if kind == "always_long":
        return 1.0 / n_rows
    if kind == "primary_raw":
        active = np.ones(len(r), dtype=bool)
    elif kind == "tau":
        active = p >= float(param)
    elif kind == "top_frac":
        rank = r.groupby("ts")["p_meta"].rank(method="first", ascending=False).to_numpy("float64")
        k = np.maximum(1.0, np.round(float(param) * n_rows))
        active = rank <= k
    else:
        raise ValueError(f"unknown variant {kind!r}")
    tmp = pd.DataFrame({"ts": ts, "a": active.astype("float64")})
    n_active = tmp.groupby("ts")["a"].transform("sum").to_numpy("float64")
    return np.where(active & (n_active > 0), sign / np.maximum(n_active, 1e-12), 0.0)


def portfolio_pnl(r: pd.DataFrame, w: np.ndarray):
    """Net P&L series and turnover series over rebalance dates.

    P&L_t = sum_i w_i,t * r_h,i,t - sum_i |w_i,t - w_i,t-1| * 0.5 * spread_bps_i * 1e-4
    (w at the very first rebalance date is compared against 0 for every instrument).
    """
    rr = pd.DataFrame({
        "ts": r["ts"].to_numpy(),
        "code": r["code"].astype(str).to_numpy(),
        "w": np.asarray(w, dtype="float64"),
        "r_h": r["r_h"].to_numpy("float64"),
        "spread_bps_med": r["spread_bps_med"].to_numpy("float64"),
    })
    W = rr.pivot_table(index="ts", columns="code", values="w", aggfunc="sum").fillna(0.0).sort_index()
    R = rr.pivot_table(index="ts", columns="code", values="r_h", aggfunc="first")
    R = R.reindex(index=W.index, columns=W.columns).fillna(0.0)
    sp_map = rr.groupby("code")["spread_bps_med"].median().reindex(W.columns).fillna(0.0)
    S = np.broadcast_to(sp_map.to_numpy("float64"), W.shape)
    W_prev = W.shift(1).fillna(0.0)
    turn_mat = (W - W_prev).abs()
    gross = (W.to_numpy("float64") * R.to_numpy("float64")).sum(axis=1)
    cost = (turn_mat.to_numpy("float64") * 0.5 * S * 1e-4).sum(axis=1)
    turn = turn_mat.sum(axis=1).to_numpy("float64")
    net = pd.Series(gross - cost, index=W.index, name="net")
    return net, pd.Series(turn, index=W.index, name="turn")


def _metrics(net: pd.Series, turn: pd.Series, fold_of: pd.Series, h: int, tf: str,
             active_frac: float) -> dict:
    ppy = (252.0 if tf == "1d" else 252.0 * 24.0) / h
    x = net.to_numpy("float64")
    n = int(x.size)
    if n == 0:
        return {"n_periods": 0}
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 2 else float("nan")
    sharpe = _sharpe(x, ppy)
    tstat = float(mu / (sd / math.sqrt(n))) if n > 2 and np.isfinite(sd) and sd > 0 else float("nan")
    ann_ret = float(mu * ppy)
    ann_vol = float(sd * np.sqrt(ppy)) if np.isfinite(sd) else float("nan")
    cum = float(np.expm1(np.log1p(np.clip(x, -0.99, None)).sum()))
    fo = fold_of.reindex(net.index).to_numpy()
    fold_sharpes = {}
    for f in sorted(pd.unique(fo[pd.notna(fo)])):
        fold_sharpes[str(f)] = _sharpe(x[fo == f], ppy)
    return {
        "n_periods": n,
        "sharpe": sharpe,
        "tstat": tstat,
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "turnover": float(turn.mean()),
        "psr": float(psr(x)),
        "cumulative": cum,
        "active_frac": float(active_frac),
        "fold_sharpes": fold_sharpes,
    }


def _rebalance_rows(d: pd.DataFrame, h: int) -> pd.DataFrame:
    """Keep sorted(test dates)[::h] per fold."""
    keep = set()
    for _, g in d.groupby("fold", observed=True):
        dates = np.sort(g["ts"].unique())
        keep.update(pd.Index(dates[::h]).tolist())
    out = d[d["ts"].isin(keep)].sort_values(["ts", "code"]).reset_index(drop=True)
    return out


def _active_frac(r: pd.DataFrame, w: np.ndarray) -> float:
    tmp = pd.DataFrame({"ts": r["ts"].to_numpy(), "a": (np.abs(w) > 0).astype("float64")})
    g = tmp.groupby("ts")["a"]
    return float((g.sum() / g.size()).mean())


def evaluate_predictions(d: pd.DataFrame, h: int, tf: str, thresholds, top_fracs,
                         rules=RULES) -> list[dict]:
    """Evaluate every variant for one horizon on the stacked prediction frame."""
    rows: list[dict] = []
    # ---- baseline: always 1 (all instruments long, equal weight, no meta)
    all_rows = d.drop_duplicates(["fold", "ts", "code"], keep="first")
    if len(all_rows):
        ra = _rebalance_rows(all_rows, h)
        wa = _variant_weights(ra, "always_long", float("nan"))
        net, turn = portfolio_pnl(ra, wa)
        fold_of = ra.drop_duplicates("ts").set_index("ts")["fold"]
        m = _metrics(net, turn, fold_of, h, tf, _active_frac(ra, wa))
        rows.append({"rule": "always1", "h": h, "variant": "always_long", "param": None, **m})

    for rule in rules:
        dr = d[d["rule"] == rule]
        if len(dr) == 0:
            continue
        r = _rebalance_rows(dr, h)
        if len(r) == 0:
            continue
        fold_of = r.drop_duplicates("ts").set_index("ts")["fold"]
        variants: list[tuple[str, float]] = [("primary_raw", 0.0)]
        variants += [("tau", float(t)) for t in thresholds]
        variants += [("top_frac", float(f)) for f in top_fracs]
        for kind, param in variants:
            w = _variant_weights(r, kind, param)
            net, turn = portfolio_pnl(r, w)
            m = _metrics(net, turn, fold_of, h, tf, _active_frac(r, w))
            rows.append({"rule": rule, "h": h, "variant": kind, "param": param, **m})
    return rows


# ----------------------------------------------------------------------------- reporting
def _clean(obj):
    """Make an object JSON-safe (NaN/inf -> None, numpy scalars -> python)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def format_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        fs = r.get("fold_sharpes", {}) or {}
        row = {
            "rule": r["rule"], "h": r["h"], "variant": r["variant"],
            "param": "-" if r.get("param") is None else r["param"],
            "n": r.get("n_periods"), "sharpe": r.get("sharpe"), "t": r.get("tstat"),
            "ann_ret": r.get("ann_ret"), "ann_vol": r.get("ann_vol"),
            "turn": r.get("turnover"), "psr": r.get("psr"), "cum": r.get("cumulative"),
            "act": r.get("active_frac"),
        }
        for f in ("f1", "f2", "f3", "f4", "f5"):
            row[f] = fs.get(f)
        rows.append(row)
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c not in ("rule", "variant", "param"):
            df[c] = pd.to_numeric(df[c], errors="coerce").round(3)
    return df


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Meta-labeling of SKULD primary rules (SMA200, TSMOM).")
    ap.add_argument("--tf", default="1d", choices=["1d", "1h"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 20])
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--rules", nargs="+", default=list(RULES), choices=list(RULES))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-jobs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-estimators", type=int, default=PARAMS["n_estimators"])
    ap.add_argument("--early-stopping", type=int, default=50)
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.50, 0.55, 0.60, 0.65])
    ap.add_argument("--top-fracs", nargs="+", type=float, default=[0.50, 0.30])
    ap.add_argument("--panel-dir", default=str(ROOT / "data" / "panel"))
    ap.add_argument("--spreads", default=str(ROOT / "data" / "spreads.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "out" / "meta"))
    ap.add_argument("--report", default=None)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args(argv)

    report_path = Path(args.report) if args.report else ROOT / "reports" / f"meta_label_{args.tf}.json"
    fold_names = args.folds or [f.name for f in FOLDS[args.tf]]
    jobs = [
        (args.tf, list(args.horizons), h, fn, args.seed, args.n_jobs, args.n_estimators,
         args.early_stopping, args.panel_dir, args.spreads, args.out_dir, tuple(args.rules))
        for h in args.horizons for fn in fold_names
    ]

    fits: list[dict] = []
    if not args.skip_train:
        if args.workers <= 1:
            for j in jobs:
                recs = run_task(j)
                fits += recs
                print(json.dumps(_clean(recs)), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(run_task, j) for j in jobs]
                for fut in as_completed(futs):
                    recs = fut.result()
                    fits += recs
                    print(json.dumps(_clean(recs)), flush=True)

    results: list[dict] = []
    for h in args.horizons:
        frames = []
        for fn in fold_names:
            p = Path(args.out_dir) / args.tf / f"h{h}" / f"{fn}_s{args.seed}.parquet"
            if p.exists():
                frames.append(pd.read_parquet(p))
        if not frames:
            continue
        dh = pd.concat(frames, ignore_index=True)
        dh["ts"] = pd.to_datetime(dh["ts"], utc=True)
        results += evaluate_predictions(dh, h, args.tf, args.thresholds, args.top_fracs,
                                        rules=tuple(args.rules))

    payload = {
        "tf": args.tf, "seed": args.seed, "rules": list(args.rules),
        "horizons": list(args.horizons), "thresholds": list(args.thresholds),
        "top_fracs": list(args.top_fracs), "params": PARAMS,
        "fits": fits, "results": results,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(_clean(payload), indent=1), encoding="utf-8")

    if results:
        tab = format_table(results)
        with pd.option_context("display.width", 240, "display.max_rows", 300,
                               "display.max_columns", 40):
            print("\n=== meta-label evaluation (net of spread turnover costs) ===")
            print(tab.to_string(index=False))
    print(f"\nwrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
