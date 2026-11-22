"""Local side: export every mach factor output as per-day percentile ranks on the MFTG axes.

Reads <mach store>/factors/catalog.csv (written by `pixi run mach catalog` in ~/projects/mach): one row per output,
key = slug or slug__variant, values = blosc2 [rows, N_pad] float32 whose first row is mach calendar index t_first
(calendar and code axis in <store>/axes/).
Output per output key: <out>/<key>.npz  pct uint16 [D, N] (0 = missing, 1..65535 = percentile among names with a value
that day, ties averaged), d0 = first MFTG axis index of the rows, mode = 'full'.  Dates/codes follow MFTG axes.npz,
capped at its last date.
usage: export_delta.py axes.npz out_dir nproc [keys.txt]   (keys.txt: one catalog key per line; default = all)
"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd, blosc2
from multiprocessing import Pool

MACH = Path(os.environ.get('MFTG_MACH', '/home/ivenwu/projects/data/mach'))
AX = np.load(sys.argv[1], allow_pickle=True)
DATES = pd.DatetimeIndex(AX['dates']); CODES = AX['codes']
OUT = sys.argv[2]
MCAL = pd.to_datetime(np.fromfile(MACH / 'axes' / 'calendar.i32', dtype=np.int32).astype(str), format='%Y%m%d')
MROW = DATES.get_indexer(MCAL)                                                     # mach calendar index -> MFTG day
MCOL = pd.Index(CODES).get_indexer((MACH / 'axes' / 'codes.txt').read_text().split())   # mach column -> MFTG code
CAT = pd.read_csv(MACH / 'factors' / 'catalog.csv').set_index('key')


def pct(a):
    r = pd.DataFrame(a).rank(axis=1).to_numpy(); n = np.isfinite(a).sum(1, keepdims=True)
    with np.errstate(all='ignore'): p = np.where(np.isfinite(r), np.round((r - 0.5) / np.maximum(n, 1) * 65534) + 1, 0)
    return p.astype(np.uint16)


def one(key):
    try:
        r = CAT.loc[key]
        v = blosc2.open(str(MACH / r.path))[:]
        rows = MROW[int(r.t_first):int(r.t_first) + v.shape[0]]
        ri = np.flatnonzero(rows >= 0); ci = np.flatnonzero(MCOL >= 0)
        a = np.full((len(DATES), len(CODES)), np.nan)
        a[np.ix_(rows[ri], MCOL[ci])] = v[np.ix_(ri, ci)]
        have = np.flatnonzero(np.isfinite(a).any(1))
        t0 = int(have[0]) if len(have) else len(DATES)
        p = pct(a[t0:])
        os.makedirs(os.path.dirname(f'{OUT}/{key}') or OUT, exist_ok=True)
        np.savez_compressed(f'{OUT}/{key}.npz', pct=p, d0=t0, mode='full')
        return dict(rel=key, mode='full', d0=t0, days=p.shape[0], kb=os.path.getsize(f'{OUT}/{key}.npz') // 1024)
    except Exception as e:
        return dict(rel=key, mode='err', err=repr(e)[:200])


if __name__ == '__main__':
    keys = [l.strip() for l in open(sys.argv[4]) if l.strip()] if len(sys.argv) > 4 else CAT.index.tolist()
    with Pool(int(sys.argv[3])) as p: out = p.map(one, keys, chunksize=2)
    o = pd.DataFrame(out); o.to_csv(f'{OUT}/_manifest.csv', index=False)
    print(o['mode'].value_counts().to_dict(), 'MB', o.kb.sum() / 1024)
