"""Construit data/v4/exness_costs_v4.csv (D1: pip US30=1.0) + rapport JSON de contrôle."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from skuld_v4 import costs_v4 as CV  # noqa: E402


def main() -> int:
    res = CV.build_costs_v4()
    out = ROOT / "reports" / "v4_costs_v4_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    inv = CV.invariance_check(CV.load_costs_v4())
    print(json.dumps(res["check"], indent=1))
    print("invariance:", json.dumps(inv))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
