"""Six fundamental style panels for sty_eval.py and the 14-style metrics: bp, ep, dv, roe, leverage (debt to assets), growth (net profit yoy).

Same definitions as mftg/build_extra.py used on the data lake, read from the mach store instead (read-only):
  bp = 1 / pb,  ep = 1 / pe_ttm (-0.05 when pe_ttm is null but the stock has valuation data = a loss),  dv = dv_ttm (0 when null)
      from mach daily panels pb / pe_ttm / dv_ttm;
  fi_roe, fi_debt_to_assets, fi_netprofit_yoy from <mach>/fundamental/fina_indicator.parquet: usable from the first trading day on or after
      the announcement (mach's avail), first disclosure of each (stock, quarter) kept, a record never replaces a newer quarter,
      forward-filled up to 300 trading days.
Output: <OUT>/mftg/sty6.npy [T, N, 6] fp16 (per-day rank -> normal over traded names, clipped at 3, missing = 0) + sty6_names.json.
Usage: pixi run python mftg/build_sty6.py
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from common import MACH, OUT, SHARED, load_axes


def csrank(x, ok):
    x = np.where(ok & np.isfinite(x), x, np.nan)
    r = pd.DataFrame(x).rank(axis=1).to_numpy(); n = np.isfinite(x).sum(1, keepdims=True)
    with np.errstate(all='ignore'): z = ndtri((r - 0.5) / np.maximum(n, 1))
    return np.clip(np.nan_to_num(z), -3, 3).astype(np.float32)


dates, codes = load_axes(); T, N = len(dates), len(codes)
cal = np.fromfile(MACH / 'axes' / 'calendar.i32', dtype=np.int32); mc = (MACH / 'axes' / 'codes.txt').read_text().split()
row = pd.Index(cal).get_indexer(dates.strftime('%Y%m%d').astype(int)); col = pd.Index(mc).get_indexer(codes)
assert (row >= 0).all() and (col >= 0).all() and (np.diff(row) == 1).all()
traded = np.load(SHARED / 'base' / 'traded.npy').astype(bool)


def panel(name):
    m = json.loads((MACH / 'daily' / f'{name}.json').read_text())
    a = np.memmap(MACH / 'daily' / f'{name}.f32', dtype=np.float32, mode='r', shape=(m['T'], m['N_pad']))
    return np.asarray(a[row[0]:row[-1] + 1][:, col], dtype=np.float32)


F = {}
pb, pe, dv = panel('pb'), panel('pe_ttm'), panel('dv_ttm'); have = np.isfinite(pb)
with np.errstate(all='ignore'):
    F['bp'] = 1 / pb
    F['ep'] = np.where(np.isfinite(pe), 1 / pe, np.where(have, -0.05, np.nan))
F['dv'] = np.where(have, np.nan_to_num(dv), np.nan)

fi = pd.read_parquet(MACH / 'fundamental' / 'fina_indicator.parquet', columns=['code', 'quarter', 'avail', 'prio', 'roe', 'debt_to_assets', 'netprofit_yoy'])
fi = fi.sort_values(['avail', 'prio', 'quarter'], kind='stable').drop_duplicates(['code', 'quarter'], keep='first')
prev = fi.groupby('code')['quarter'].transform(lambda s: s.cummax().shift())
fi = fi[prev.isna() | (fi['quarter'] >= prev)]
fi = fi[fi.avail >= row[0] - 300]
inv = np.full(len(mc) + 64, -1); inv[col] = np.arange(N)
ti = np.searchsorted(row, fi.avail.to_numpy(), 'left'); ci = inv[fi.code.to_numpy()]
ok = (ti < T) & (ci >= 0); fi = fi[ok].assign(ti=ti[ok], ci=ci[ok]).sort_values(['ti', 'quarter'], kind='stable')
for c in ['roe', 'debt_to_assets', 'netprofit_yoy']:
    a = np.full((T, N), np.nan, np.float32); a[fi.ti.to_numpy(), fi.ci.to_numpy()] = fi[c].to_numpy(np.float32)
    F[f'fi_{c}'] = pd.DataFrame(a).ffill(limit=300).to_numpy()
names = list(F)
X = np.stack([csrank(F[k], traded) for k in names], -1).astype(np.float16)
np.save(OUT / 'mftg' / 'sty6.npy', X); (OUT / 'mftg' / 'sty6_names.json').write_text(json.dumps(names))
print(X.shape, {k: round(float(np.isfinite(F[k])[traded].mean()), 3) for k in names})
