"""EW long benchmark on the 2017-2026 walk-forward test periods (same sample as A2 OOF)."""
import json
import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skuld import evalp  # noqa: E402
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
PD = ROOT / "data" / "panel_v3" / "1d"
H = 20
frames = [pd.read_parquet(PD / f"{c}.parquet", columns=["ts"]) for c in CODES_V3]
ts = pd.concat(frames, ignore_index=True)["ts"]
dates = evalp.weekday_dates(ts)
reb = evalp.rebalance_dates(dates, H)[:-1]
pret = evalp.period_returns(PD, CODES_V3, reb)
spreads = pd.read_csv(ROOT / "data" / "spreads_v3.csv").set_index("code")["spread_bps_med"].astype(float)

a = pd.Timestamp("2017-01-01", tz="UTC")
b = pd.Timestamp("2026-12-31", tz="UTC")
reb_test = reb[(reb >= a) & (reb <= b)]
w = pd.DataFrame({"ts": np.repeat(reb_test, len(CODES_V3)), "code": np.tile(CODES_V3, len(reb_test))})
w["w"] = 1.0 / len(CODES_V3)
pnl, det = evalp.run_weight_portfolio(w, pret, spreads=spreads, cost_mult=1.0)
st = evalp.summarize(pnl, det, h=H)
keep = ("n_periods", "sharpe", "t_hac", "ann_ret", "ann_vol", "maxdd", "fold_sharpe", "turnover")
out = {"meta": {"h": H, "window": "2017-01-01..2026-12-31 (folds v3 test windows)",
                "n_reb_dates": int(len(reb_test)), "source": "scripts/ew_test_window.py"},
       "ew_long_2017_2026": {k: st.get(k) for k in keep}}
p = ROOT / "reports" / "ew_test_window_v3.json"
p.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
print(json.dumps(out, indent=1, default=str))
print("wrote", p)
