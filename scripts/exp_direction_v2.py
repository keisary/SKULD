"""Aggregate direction v2 experiments: drift prior, reg, offset, cross-sectional IC.

Reads predictions produced by ``scripts/run_heads.py`` with ``--out-dir`` and writes
``reports/exp_direction_v2.json``. Layout expected under ``--root`` (default ``out/preds_v2``):

    <root>/1d/h{h}/f{f}_s0.parquet            prod (full heads, incl. CS targets)
    <root>/reg/1d/h{h}/f{f}_s0.parquet        reg direction variant
    <root>/prior/1d/h{h}/f{f}_s0.parquet      prior variant
    <root>/offset/1d/h{h}/f{f}_s0.parquet     offset variant

Usage:
    python scripts/exp_direction_v2.py --root out/preds_v2 --ref-dir D:/SKULD/out/preds
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

VARIANTS_BY_H = {1: ("prod", "reg"), 5: ("prod", "prior", "offset"), 20: ("prod", "prior", "offset")}
DIR_KEYS = [
    "dir_n", "dir_logloss", "dir_logloss_base", "dir_logloss_prior", "dir_logloss_offset",
    "dir_logloss_delta_base", "dir_logloss_delta_prior", "dir_logloss_delta_offset",
    "dir_brier", "dir_brier_base", "dir_brier_prior", "dir_bss_base", "dir_bss_prior",
    "dir_logloss_skill_base", "dir_logloss_skill_prior",
    "dir_auc", "dir_auc_base", "dir_auc_prior", "dir_ece", "dir_ece_base", "dir_ece_prior",
    "dir_acc", "dir_acc_base", "dir_dm_stat", "dir_dm_p", "dir_dm_prior_stat", "dir_dm_prior_p",
]


def _load_eval_heads():
    name = "eval_heads"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval_heads.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _compact(trend: dict) -> dict:
    return {k: trend[k] for k in DIR_KEYS if k in trend}


def _table_row(h: int, variant: str, trend: dict) -> dict:
    return {
        "h": h,
        "variant": variant,
        "n": trend.get("dir_n"),
        "logloss": trend.get("dir_logloss"),
        "logloss_base": trend.get("dir_logloss_base"),
        "delta_base": trend.get("dir_logloss_delta_base"),
        "logloss_prior": trend.get("dir_logloss_prior"),
        "delta_prior": trend.get("dir_logloss_delta_prior"),
        "auc": trend.get("dir_auc"),
        "auc_base": trend.get("dir_auc_base"),
        "auc_prior": trend.get("dir_auc_prior"),
        "bss_base": trend.get("dir_bss_base"),
        "bss_prior": trend.get("dir_bss_prior"),
        "ece": trend.get("dir_ece"),
        "ece_prior": trend.get("dir_ece_prior"),
        "dm_p_vs_base": trend.get("dir_dm_p"),
        "dm_p_vs_prior": trend.get("dir_dm_prior_p"),
    }


def _eval_variant(eh, pred_dir: Path, h: int, seed: int, want_cs: bool) -> dict | None:
    if not (pred_dir / "1d" / f"h{h}").exists():
        return None
    blocks = ["trend", "cs"] if want_cs else ["trend"]
    res = eh.evaluate("1d", [h], seed=seed, pred_dir=str(pred_dir), write_report=False, blocks=blocks)
    return res.get(f"h{h}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="out/preds_v2", help="v2 predictions root")
    ap.add_argument("--ref-dir", default=None, help="phase-1 reference predictions root (optional)")
    ap.add_argument("--out", default="reports/exp_direction_v2.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    if not root.is_absolute():
        root = ROOT / root
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    eh = _load_eval_heads()

    table = []
    variants_out = {}
    cs_ic = {}

    for h, variants in VARIANTS_BY_H.items():
        variants_out[f"h{h}"] = {}
        if args.ref_dir:
            ref_dir = Path(args.ref_dir)
            ref = _eval_variant(eh, ref_dir, h, args.seed, want_cs=False)
            if ref is not None:
                trend = ref["pooled"]["trend"]
                variants_out[f"h{h}"]["ref"] = {
                    "pooled": _compact(trend),
                    "per_fold": {fn: _compact(v["trend"]) for fn, v in ref["per_fold"].items()},
                }
                table.append(_table_row(h, "ref", trend))
        for variant in variants:
            pdir = root if variant == "prod" else root / variant
            res = _eval_variant(eh, pdir, h, args.seed, want_cs=(variant == "prod"))
            if res is None:
                print(f"[warn] missing predictions for h={h} variant={variant} under {pdir}")
                continue
            trend = res["pooled"]["trend"]
            variants_out[f"h{h}"][variant] = {
                "pooled": _compact(trend),
                "per_fold": {fn: _compact(v["trend"]) for fn, v in res["per_fold"].items()},
            }
            table.append(_table_row(h, variant, trend))
            if variant == "prod" and h in (5, 20):
                cs_ic[f"h{h}"] = {
                    "pooled": res["pooled"].get("cs", {}),
                    "per_fold": {fn: v.get("cs", {}) for fn, v in res["per_fold"].items()},
                }

    out = {
        "seed": args.seed,
        "root": str(root),
        "ref_dir": str(args.ref_dir) if args.ref_dir else None,
        "table": table,
        "variants": variants_out,
        "cs_ic": cs_ic,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))

    print("\n=== variant table ===")
    print(f"{'h':>3} {'variant':8s} {'logloss':>9} {'delta_base':>10} {'delta_prior':>11} {'auc':>7} {'auc_base':>8} {'auc_prior':>9}")
    for r in table:
        def fmt(v, spec=".5f"):
            return "" if v is None else format(v, spec)
        print(f"{r['h']:>3} {r['variant']:8s} {fmt(r['logloss'])} {fmt(r['delta_base'], '+.5f'):>10}"
              f" {fmt(r['delta_prior'], '+.5f'):>11} {fmt(r['auc'], '.4f'):>7}"
              f" {fmt(r['auc_base'], '.4f'):>8} {fmt(r['auc_prior'], '.4f'):>9}")
    print("\n=== CS rank IC (prod, q=mu_z_cs / p_dir_cs vs z_h_cs, HAC lag h-1) ===")
    for hkey, res in cs_ic.items():
        for score, v in res["pooled"].items():
            print(f"{hkey} pooled {score:8s} IC {v['ic']:+.4f} t_hac {v['t_hac']:+.2f} n={v['n']}")
        for fn, fold in res["per_fold"].items():
            bits = " | ".join(f"{s} {v['ic']:+.4f} (t {v['t_hac']:+.2f})" for s, v in fold.items())
            print(f"{hkey} {fn} {bits}")
    print("\nwrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
