"""Download SKULD market data through dukascopy_python.

Usage (run with the project venv python):
    python scripts/download_data.py --tf 1d --side bid --workers 6
    python scripts/download_data.py --tf 1h --side bid --workers 5
    python scripts/download_data.py --tf 1d --side ask --workers 6
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.data import DATA_DIR, download_all  # noqa: E402
from skuld.universe import CODES  # noqa: E402


def parse_dt(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc) if s else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["1d"], choices=["1d", "4h", "1h", "15m", "5m"])
    ap.add_argument("--side", default="bid", choices=["bid", "ask"])
    ap.add_argument("--codes", default="all", help="'all' or comma-separated codes")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--start", default=None, help="ISO date override (UTC)")
    ap.add_argument("--end", default=None)
    args = ap.parse_args()

    codes = CODES if args.codes == "all" else [c.strip() for c in args.codes.split(",") if c.strip()]
    unknown = [c for c in codes if c not in CODES]
    if unknown:
        print("unknown codes:", unknown)
        return 2

    results = download_all(
        codes,
        args.tf,
        side=args.side,
        workers=args.workers,
        force=args.force,
        start=parse_dt(args.start),
        end=parse_dt(args.end),
    )

    out_dir = DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{'_'.join(args.tf)}_{args.side}"
    report_path = out_dir / f"_download_report_{tag}.json"
    report_path.write_text(json.dumps(results, indent=1), encoding="utf-8")

    ok = [r for r in results if r.get("status") in ("ok", "cached")]
    failed = [r for r in results if r.get("status") == "failed"]
    print(f"\nDONE ok={len(ok)} failed={len(failed)} report={report_path}")
    for r in failed:
        print("  FAIL", r.get("tf"), r.get("code"), r.get("error"))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
