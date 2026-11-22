"""Per-factor panels on the MFTG axes from the mach factor library.

hybrid/export_delta.py exports every mach output as per-day percentile ranks (delta/<key>.npz, mode 'full');
this script turns them into model panels.

Per factor out/<rel>.npy: fp16 [T, N] per-day rank-gauss over the MFTG universe (univ.npy), missing = 0 (NaN-free,
same convention as extra.npy). out/_stats.csv: coverage and report-only ICs:
  ic_y10   RankIC with the y10 label (t+1 open -> t+11 open)
  ic_gap   RankIC with the next overnight gap ln(open(t+1)/close(t))   -> large |ic| = look-ahead
  ic_ret0  RankIC with the same-day return ln(close(t)/close(t-1))     (informational)
usage: build_factors.py --delta DIR --out DIR [--rels a,b] [--nproc 24]
"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.special import ndtri

H = os.environ.get('MFTG_HYBRID', 'build/hybrid')

AX = np.load(f'{H}/e2e/axes.npz', allow_pickle=True)
DATES = pd.DatetimeIndex(AX['dates']).strftime('%Y-%m-%d'); CODES = AX['codes']
DI, CI = pd.Index(DATES), pd.Index(CODES); T, N = len(DATES), len(CODES)



def rankgauss(x, ok):
    x = np.where(ok & np.isfinite(x), x, np.nan)
    r = pd.DataFrame(x).rank(axis=1).to_numpy(); n = np.isfinite(x).sum(1, keepdims=True)
    with np.errstate(all='ignore'): z = ndtri((r - 0.5) / np.maximum(n, 1))
    return np.nan_to_num(z).astype(np.float32)


def daily_ic(z, y, ok):
    """Mean per-day Pearson of two rank-gauss panels over names where both exist."""
    out = np.full(T, np.nan)
    for t in range(T):
        m = ok[t] & np.isfinite(y[t]) & (z[t] != 0)
        if m.sum() >= 300: out[t] = np.corrcoef(z[t, m], y[t, m])[0, 1]
    return out


def init(univ_, targets_):
    global UNIV, TGT; UNIV, TGT = univ_, targets_


def one(job):
    rel, mode, out = job
    try:
        p = np.zeros((T, N), np.uint16)
        e = np.load(f'{A.delta}/{rel}.npz'); d0 = int(e['d0']); p[d0:] = e['pct']
        x = np.where(p > 0, p.astype(np.float32), np.nan)
        z = rankgauss(x, UNIV)
        os.makedirs(os.path.dirname(f'{out}/{rel}'), exist_ok=True)
        np.save(f'{out}/{rel}.npy', z.astype(np.float16))
        cov = ((z != 0) & UNIV).sum(1) / np.maximum(UNIV.sum(1), 1)
        s = dict(rel=rel, mode=mode)
        s['first'] = DATES[int(np.argmax(cov >= 0.5))] if (cov >= 0.5).any() else ''
        s['last'] = DATES[T - 1 - int(np.argmax(cov[::-1] >= 0.5))] if (cov >= 0.5).any() else ''
        tt = DATES >= '2020-01-02'
        s['cov_mean'] = float(cov[tt].mean()); s['cov_p05'] = float(np.quantile(cov[tt], 0.05))
        s['frac_days_cov50'] = float((cov[tt] >= 0.5).mean())
        for y in range(2020, 2027): s[f'cov_{y}'] = float(cov[(DATES >= f'{y}-01-01') & (DATES <= f'{y}-12-31')].mean())
        for k, y in TGT.items():
            ic = daily_ic(z, y, UNIV); s[f'ic_{k}'] = float(np.nanmean(ic)); s[f'icir_{k}'] = float(np.nanmean(ic) / np.nanstd(ic))
        return s
    except Exception as ex:
        return dict(rel=rel, mode='err', err=repr(ex)[:300])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--delta', default=f'{H}/delta'); ap.add_argument('--out', default=f'{H}/panel')
    ap.add_argument('--rels', default=''); ap.add_argument('--nproc', type=int, default=24)
    A = ap.parse_args()
    man = pd.read_csv(f'{A.delta}/_manifest.csv')
    if A.rels: man = man[man.rel.isin(A.rels.split(','))]
    jobs = [(r.rel, r.mode, A.out) for r in man.itertuples() if r.mode == 'full']
    univ = np.load(f'{H}/e2e/univ.npy').astype(bool)
    dl = np.load(f'{H}/e2e/daily.npy').astype(np.float32)
    gap = np.vstack([dl[1:, :, 0], np.full((1, N), np.nan, np.float32)])       # ln(open(t+1)/close(t)), stored at t
    tr = dl[:, :, 9] > 0 if dl.shape[2] > 9 else np.ones((T, N), bool)        # traded flag
    gap[~np.vstack([tr[1:], np.zeros((1, N), bool)])] = np.nan
    ret0 = np.where(tr, dl[:, :, 3], np.nan)
    tg = {'y10': np.load(f'{H}/e2e/y10.npy'), 'gap': gap, 'ret0': ret0}
    tg = {k: rankgauss(v, univ) for k, v in tg.items()}
    tg = {k: np.where(v == 0, np.nan, v) for k, v in tg.items()}
    print('jobs', len(jobs), flush=True)
    with Pool(A.nproc, initializer=init, initargs=(univ, tg)) as pool: res = pool.map(one, jobs, chunksize=1)
    st = pd.DataFrame(res); os.makedirs(A.out, exist_ok=True)
    f = f'{A.out}/_stats.csv'
    if A.rels and os.path.exists(f): st = pd.concat([pd.read_csv(f).query('rel not in @st.rel'), st])
    st.to_csv(f, index=False); print(st['mode'].value_counts().to_dict())
