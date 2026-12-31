"""CLI — collecte MT5 (symbol_info) → data/v4/mt5_symbols.json (NON_MESURE si terminal absent)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from skuld_v4 import mt5_collector  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(mt5_collector.main())
