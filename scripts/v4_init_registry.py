"""Initialise le registre append-only SKULD v4 (N_cumule=72, N_era=0, N_forward=0, N_eff=73)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"),):
    if p not in sys.path:
        sys.path.insert(0, p)

from skuld_v4 import registry as R  # noqa: E402


def main() -> int:
    entries = R.read_entries()
    if entries:
        print("registry exists:", len(entries), "entries; verify =", R.verify())
        return 0
    R.append({"type": "meta", "project": "SKULD", "schema_version": "v4.0.0",
              "n_cumule": 72, "n_era": 0, "n_forward": 0, "n_eff_conservative": 73,
              "budget_v4_max_trials": 24, "note": "init at v3-final (commit 00a49f4)"})
    R.append({"type": "note", "legacy_exploratory_unregistered": "T71b",
              "n_eff_conservative": 73,
              "note": "T71b = 0.7*T68 + 0.3*S_old, non compte dans N_cumule=72 ; borne conservatrice "
                      "N_eff=73 pour tout DSR/PBO/SPA."})
    R.append({"type": "note", "n_cumule": 72, "n_era": 0, "n_forward": 0,
              "note": "Phase A (audit, couts MT5, registre) : 0 essai consomme."})
    print(json.dumps(R.verify(), indent=1))
    print(json.dumps(R.counters(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
