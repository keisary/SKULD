"""Fold definitions for the SKULD v3 refonte (2017+ because CHI/US2000/XPT start later)."""
from __future__ import annotations

from skuld.splits import Fold

FOLDS_1D_V3: list[Fold] = [
    Fold("f1", "2016-12-31", "2017-01-01", "2018-12-31"),
    Fold("f2", "2018-12-31", "2019-01-01", "2020-12-31"),
    Fold("f3", "2020-12-31", "2021-01-01", "2022-12-31"),
    Fold("f4", "2022-12-31", "2023-01-01", "2024-12-31"),
    Fold("f5", "2024-12-31", "2025-01-01", "2026-12-31"),
]

FOLDS_V3 = {"1d": FOLDS_1D_V3}

# Year bounds matching FOLDS_1D_V3 (used by evalp.summarize fold_sharpe when set as
# evalp.FOLD_BOUNDS in v3 scripts; the phase-2 FOLD_BOUNDS stays untouched otherwise).
FOLD_BOUNDS_V3: dict[str, tuple[int, int]] = {
    "f1": (2017, 2018), "f2": (2019, 2020), "f3": (2021, 2022), "f4": (2023, 2024), "f5": (2025, 2026),
}
