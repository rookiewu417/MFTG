"""Shared paths and panel helpers for the dataset build (runs locally, next to the mach store and the data lake).

Data source: the mach store (MACH, built by ~/projects/mach) for daily panels and the 15-second bars. Two inputs mach does
not hold are read from the data lake (LAKE): 5-minute bars before 2020-01-02 (mach's 15s store starts there) and the
CSI300 / CSI500 / CSI1000 constituent snapshots.
"""
import os
from pathlib import Path
import numpy as np

# pandas / duckdb are imported inside the helpers that need them: mftg/build_intra15s.py imports this module in mach's environment
ROOT = Path(__file__).resolve().parents[1]                                       # repo root
RUNS = ROOT / 'runs' / 'mftg'                                                    # prediction files of the MFTG members
LAKE = Path(os.environ.get('MFTG_LAKE', '/home/ivenwu/projects/data/ashare'))   # data lake: index weights, 5-min bars before 2020
MACH = Path(os.environ.get('MFTG_MACH', '/home/ivenwu/projects/data/mach'))     # mach store: axes/, daily/, intraday15s/, factors/
FACTOR_LIB = MACH
CATALOG = MACH / 'factors'                                                       # factors/catalog.csv (pixi run mach catalog)
OUT = Path(os.environ.get('MFTG_OUT', ROOT / 'build' / 'mach'))                 # built arrays (outputs of shared/ and mftg/ builders)
SHARED = OUT / 'shared'   # base/ and axes.npz: panels every line uses

CAL_START = os.environ.get('MFTG_CAL_START', '2018-07-01')   # 6 months of look-back before the first sequence sample (2019-01)
CAL_END = os.environ.get('MFTG_CAL_END', '2026-11-25')       # last day of the panel: mach daily panels and 15s store both reach it
UNIV_WARMUP = 120               # the universe is empty on the first 120 trading days of the panel (look-back warm-up; the first
                                # sample day is 2018-12-25, as in every run before the mach migration)
INTRA15S_START = '2020-01-02'   # first day of mach's 15s store; intraday bars before it come from the lake's 5-min bars
AXIS_BASE_END = '2026-09-10'    # code axis: codes traded in [CAL_START, AXIS_BASE_END] sorted (the axis of every run before the
                                # mach migration), later listings appended in order of first trading day, so old stock indices stay valid
TAB_START = '2020-01-02'   # mach factor coverage starts here
GRID_EVERY = 2             # tabular rows are built on every 2nd trading day ...
DENSE_START = '2024-07-01' # ... and on every trading day from the first test block on


def con():
    import duckdb
    c = duckdb.connect()
    c.execute('SET threads TO 12')
    return c


def load_axes():
    import pandas as pd
    d = np.load(SHARED / 'axes.npz', allow_pickle=True)
    return pd.DatetimeIndex(d['dates']), d['codes']


def to_panel(df, dates, codes, value_cols, date_col='trade_date', code_col='ts_code', dtype=np.float32):
    """Scatter a long frame into [T, N] (or [T, N, K]) arrays; unmatched rows are dropped, duplicates keep last."""
    import pandas as pd
    di = pd.Index(dates).get_indexer(pd.to_datetime(df[date_col]))
    ci = pd.Index(codes).get_indexer(df[code_col])
    ok = (di >= 0) & (ci >= 0)
    out = {}
    for c in value_cols:
        a = np.full((len(dates), len(codes)), np.nan, dtype)
        a[di[ok], ci[ok]] = df[c].to_numpy()[ok]
        out[c] = a
    return out
