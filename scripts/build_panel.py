"""Build SKULD panels (features + labels) from validated bars.

Usage:
    python scripts/build_panel.py --tf 1d --workers 4
    python scripts/build_panel.py --tf 1h --workers 4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.panel import build_panel  # noqa: E402
from skuld.universe import CODES  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["1d"], choices=["1d", "1h"])
    ap.add_argument("--codes", default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    codes = CODES if args.codes == "all" else [c.strip() for c in args.codes.split(",") if c.strip()]
    rc = 0
    for tf in args.tf:
        res = build_panel(tf, codes=codes, workers=args.workers, force=args.force)
        failed = [r for r in res if r.get("status") == "failed"]
        ok = [r for r in res if r.get("status") in ("ok", "cached")]
        print(f"\n{tf}: ok={len(ok)} failed={len(failed)}")
        for r in failed:
            print("  FAIL", r["code"], r["error"])
        rc |= 1 if failed else 0
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
