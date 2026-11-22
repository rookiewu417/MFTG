"""Risk exposures of the hybrid models vs the current MFTG models (cwd = Portfolio).

Styles and industry come from ../Portfolio/risk.py (size, beta, momentum, reversal, volatility, liquidity, value; SW-1).
Weekly cross-sections (every 5th signal date) on the tradable universe, per block:
  corr_<s>    cross-sectional corr of the signal with style s (signed; mean over dates), sd_<s> its std over dates
  top_<s>     mean style z of the signal's top decile (the long book's tilt, in style sigma)
  r2_sty / r2_ind / r2_all   share of the signal's cross-sectional variance explained by styles / industries / both
  ic, ic_res  RankIC with y10, and of the residual after styles + industries (the pure-alpha part)
  corr_cand   cross-sectional corr with the current candidate (dDMV9+H256_6+C800_6+fVOL9)
usage: python exposure.py [NAME=m1+m2 ...]  -> $HYB_OUT/exposure_{dates,blocks,summary_is,summary_oos}.csv
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, os.getcwd())
import backtest as bt
from risk import STY, names, zs
from common import pred_file

OUT = Path(os.environ.get('HYB_OUT', Path(os.environ['PROJECTS_DIR']) / 'MFTG' / 'hybrid'))
BL8 = ['2022H2', '2023H1', '2023H2', '2024H1', '2024H2', '2025H1', '2025H2', '2026H1']
BLOCKS = BL8 + ['2026H2X']
E = 'mftg/e2e/'
OTH = [E + 'H256_6', E + 'C800_6', E + 'fVOL9']
SIG = {
    'NEU4(推荐)': [E + 'DailyNeu', E + 'H256_6', E + 'C800_6', E + 'FullNeu'],
    'CAND(候选)': [E + 'dDMV9'] + OTH,
    'CAND3(dDMV3种子)': [E + 'dDMV'] + OTH,
    'CAND_hX660': [E + 'hX660'] + OTH,
    'CAND_hX660d2': [E + 'hX660d2'] + OTH,
    'dDMV': [E + 'dDMV'],
    'hDMV': [E + 'hDMV'],
    'hX660': [E + 'hX660'],
    'hX660d2': [E + 'hX660d2'],
}
for a in sys.argv[1:]:          # extra signals: NAME=member+member (members under mftg/e2e/, e.g. hF660 or hF660+H256_6+C800_6+fVOL9)
    k, v = a.split('='); SIG[k] = [E + m for m in v.split('+')]
Y = np.load(bt.B / 'y10.npy')


def panel(members, b):
    """Equal-weight mean of per-date z-scored members over the stocks they share -> [T,N] (NaN elsewhere)."""
    Ps = [bt.score_panel(bt.load_scores({b: pred_file(m, b)}), 0) for m in members]
    return np.mean(Ps, 0)


def cs(a, b):
    a = a - a.mean(); b = b - b.mean(); return float(a @ b / (np.sqrt((a @ a) * (b @ b)) + 1e-12))


def rk(x): return pd.Series(x).rank().to_numpy()


def stats(S, C, b):
    days = np.where(np.isfinite(S).sum(1) > 500)[0][::5]; rows = []
    for t in days:
        e = np.where(bt.univ[t] & np.isfinite(S[t]))[0]
        s = zs(S[t, e]); X = np.column_stack([zs(STY[f][t, e]) for f in names])
        ind = bt.industry[t, e]; D = np.column_stack([(ind == j).astype(float) for j in np.unique(ind[ind >= 0])] + [np.ones(len(e))])
        r = {'block': b, 't': t}
        for k, f in enumerate(names): r[f'corr_{f}'] = cs(s, X[:, k])
        top = np.argsort(-s)[:len(e) // 10]
        for k, f in enumerate(names): r[f'top_{f}'] = float(X[top, k].mean())
        tss = s @ s; fit = {}
        for nm, A in [('sty', np.column_stack([X, np.ones(len(e))])), ('ind', D), ('all', np.column_stack([X, D]))]:
            beta, *_ = np.linalg.lstsq(A, s, rcond=None); res = s - A @ beta; r[f'r2_{nm}'] = 1 - (res @ res) / tss
            fit[nm] = s - res
            if nm == 'all': resid = res
        y = Y[t, e]; m = np.isfinite(y)
        if m.sum() > 300:
            r['ic'] = cs(rk(s[m]), rk(y[m])); r['ic_res'] = cs(rk(resid[m]), rk(y[m]))
            r['ic_styfit'] = cs(rk(fit['sty'][m]), rk(y[m])); r['ic_indfit'] = cs(rk(fit['ind'][m]), rk(y[m]))   # what the style / industry part alone earns
            pm = m & (s >= np.quantile(s, 0.7))                              # inside the long-only candidate pool (top 30%)
            r['pool_ic'] = cs(rk(s[pm]), rk(y[pm])); r['pool_ic_res'] = cs(rk(resid[pm]), rk(y[pm]))
        c = C[t, e]; mc = np.isfinite(c)
        if mc.sum() > 300: r['corr_cand'] = cs(s[mc], c[mc])
        rows.append(r)
    return rows


if __name__ == '__main__':
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
    rows = []
    for b in BLOCKS:
        C = panel(SIG['CAND(候选)'], b)
        for nm, mem in SIG.items():
            S = C if nm == 'CAND(候选)' else panel(mem, b)
            for r in stats(S, C, b): r['sig'] = nm; rows.append(r)
        print('done', b, flush=True)
    d = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / 'exposure_dates.csv', index=False)
    num = [c for c in d.columns if c not in ('block', 't', 'sig')]
    blk = d.groupby(['sig', 'block'])[num].mean().reset_index(); blk.to_csv(OUT / 'exposure_blocks.csv', index=False)
    order = list(SIG)
    for part, bl in [('in-sample 8 windows', BL8), ('OOS 2026H2X', ['2026H2X'])]:
        g = d[d.block.isin(bl)].groupby('sig')
        sm = g[num].mean()
        for f in names: sm[f'sd_{f}'] = g[f'corr_{f}'].std()
        sm = sm.reindex(order); sm.to_csv(OUT / f'exposure_summary_{"is" if bl is BL8 else "oos"}.csv')
        print('\n==', part)
        print(sm[[f'corr_{f}' for f in names]].round(3).to_string())
        print(sm[[f'top_{f}' for f in names]].round(3).to_string())
        print(sm[['r2_sty', 'r2_ind', 'r2_all', 'ic', 'ic_res', 'ic_styfit', 'ic_indfit', 'pool_ic', 'pool_ic_res', 'corr_cand']].round(3).to_string())
        print(sm[[f'sd_{f}' for f in names]].round(3).to_string())
    for k in ['ic', 'ic_res', 'ic_styfit', 'ic_indfit', 'pool_ic']:      # per block, to locate where a model wins / loses
        print('\n== per block:', k); print(blk.pivot(index='block', columns='sig', values=k)[order].round(3).to_string())
