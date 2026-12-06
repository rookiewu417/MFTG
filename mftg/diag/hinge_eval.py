"""Right-tail hinge IC: does it measure something the existing metrics do not?  Zero-GPU check on predictions that already exist.

Written 2026-12-05 before any number from it was seen.  Purpose: the factor version is to be judged on 'long side + alpha'; the metric
proposed for that is, per weekly cross-section (tradable universe, as in sig_eval.py),
    e      = residual of zrank(y10) on X                       X = SW-1 industry dummies + log circ mv + beta / volatility / liquidity / momentum
    H_res  = corr( max(rp - Q70(rp), 0), e )                   rp = residual of zrank(score) on X      (head defined by the style-free score; primary)
    H_raw  = corr( max(u - 0.7, 0), e )                        u  = (rank(score) - 0.5) / n            (head defined by the raw score; guardrail)
    e10    = mean residual of raw y10 on X inside the top 10% by raw score, in bp per 10 days (not annualised);  e10r: top 10% by rp
next to the existing ic / nic / head_ic.  X has the 5 base styles here; the 14-style version needs panels that are not rebuilt yet.

Two questions, answered on the 8 in-sample half-years (2026H2X printed for the record only):
 1. Resolution.  NOISE[m] = largest absolute mean difference among the three seed-only swaps of the dDMV slot (dDMV / dDMV_s2 / dDMV_s3,
    other members fixed), as in slot_eval.py.  s.e. of a paired weekly difference by a moving-block bootstrap, blocks of 4 weeks (y10 overlap).
 2. Is it only neutral IC on another scale?  Contrasts whose nic and head_ic effects are already known (TRACKS: training length, label run):
       CAND - NEU4;  dDMVm - dDMV in the slot (6 seeds);  member level, same trajectory: {Daily-Neu, H256, C800, dDMV} x {HALF, CAP6} - FULL;
       ensemble NEU4x CAP6 - FULL.
    Reading fixed here:
       'rescaled neutral IC'  if in every contrast the mean difference of H has the sign of the nic difference and the weekly differences
                              of H and nic correlate >= 0.9  -> the metric adds nothing about the long side, choose another one first;
       'long-side metric'     if in the contrasts where nic and head_ic differ in sign, H sides with head_ic in most of them;
       otherwise reported as mixed.
Added after the 5-style run (same code, nothing else changed): argument 14 -> X = industry dummies + the 14 styles of sty_eval.py
(size, non-linear size, beta, volatility, liquidity, momentum, 20 / 5 day reversal, bp, ep, dividend yield, roe, leverage, growth), read from
<OUT>/mftg/sty14.npy.  Also added then, to see whether H is specific to the long side: the mirrored left-tail metrics
    L_res = corr( -max(Q30(rp) - rp, 0), e )   (positive = the bottom 30% is picked and ordered well)      e1r = mean residual y10 of the bottom 10% by rp (bp).
Usage: pixi run python -W ignore mftg/diag/hinge_eval.py [14]   -> runs/mftg/_sig_eval/hinge0/  (hinge14/ with 14)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')     # one BLAS thread per pool worker: 9 workers x 12 threads made these scripts 30x slower
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sig_eval as S

STY14 = len(sys.argv) > 1 and sys.argv[1] == '14'
OUT = S.RUNS / '_sig_eval' / ('hinge14' if STY14 else 'hinge0')
if STY14: X14 = np.load(S.OUT / 'mftg' / 'sty14.npy', mmap_mode='r')     # mftg/build_sty14.py: the same columns the training uses


def design(t, j):
    if not STY14: return S.design(t, j)
    ii = S.IND[t, j]
    return np.column_stack([(ii == k).astype(float) for k in np.unique(ii)] + [np.nan_to_num(np.asarray(X14[t, j], dtype=float))])
M, TJ = '_merge/mach', '_merge/traj'
REST = [[f'{M}/H256_6'], [f'{M}/C800_6'], ['mach/fVOLf']]
SPECS = {   # name -> list of slots; a slot = runs averaged then z-scored per day (one vote); ensemble = mean of the slots
    'ref_a': [['mach/dDMV']] + REST, 'ref_b': [['mach/dDMV_s2']] + REST, 'ref_c': [['mach/dDMV_s3']] + REST,
    'ref_ab': [['mach/dDMV', 'mach/dDMV_s2']] + REST, 'new_ab': [['mach/dDMVm', 'mach/dDMVm_s2']] + REST,
    'CAND': [[f'{M}/dDMV9']] + REST, 'NEU4': [['mach/Daily-Neu'], ['mach/H256'], ['mach/C800'], ['mach/Full-Neu']],
    'N4x_FULL': [[f'{TJ}/Daily-Neu_FULL'], [f'{TJ}/H256_FULL'], [f'{TJ}/C800_FULL'], ['mach/Full-Neu']],
    'N4x_CAP6': [[f'{TJ}/Daily-Neu_CAP6'], [f'{TJ}/H256_CAP6'], [f'{TJ}/C800_CAP6'], ['mach/Full-Neu']],
    **{f'{m}_{v}': [[f'{TJ}/{m}_{v}']] for m in ['Daily-Neu', 'H256', 'C800', 'dDMV'] for v in ['FULL', 'HALF', 'CAP6']}}
NULL = [('ref_b', 'ref_a'), ('ref_c', 'ref_a'), ('ref_c', 'ref_b')]
PAIRS = [('CAND', 'NEU4'), ('new_ab', 'ref_ab'), ('N4x_CAP6', 'N4x_FULL')] + \
        [(f'{m}_{v}', f'{m}_FULL') for m in ['Daily-Neu', 'H256', 'C800', 'dDMV'] for v in ['HALF', 'CAP6']]
METRICS = ['ic', 'nic', 'head_ic', 'H_res', 'H_raw', 'e10', 'e10r', 'L_res', 'e1r']


def zs(s): return s.groupby(level=0).transform(lambda v: (v - v.mean()) / (v.std() + 1e-12))
def pear(a, b): return float(np.corrcoef(a, b)[0, 1])


GAUSS = False   # True (set by the scripts written after 2026-12-06): rp = residual of the rank-gauss score instead of its uniform rank; the label side stays as it is


def hinge_scores(p, y, X, vol=None):
    """p score, y raw y10, X design -> dict of the weekly metrics.  vol (z-scored volatility) adds tvr = its mean in the top 10% by rp."""
    n = len(p); zp = S.grank(p) if GAUSS else S.zrank(p); rp = S.resid(zp, X); e = S.resid(S.zrank(y), X); ey = S.resid(y, X)
    o = np.argsort(p); top = o[-int(n * 0.3):]; u = (S.rank(p) - 0.5) / n; k = n // 10
    xv = {} if vol is None else {'tvr': float(np.nanmean(vol[np.argsort(rp)[-k:]]))}
    return {**xv, 'ic': S.ric(p, y), 'nic': S.ric(rp, y), 'head_ic': S.ric(p[top], y[top]),
            'H_res': pear(np.maximum(rp - np.quantile(rp, 0.7), 0), e), 'H_raw': pear(np.maximum(u - 0.7, 0), e),
            'e10': 1e4 * float(ey[o[-k:]].mean()), 'e10r': 1e4 * float(ey[np.argsort(rp)[-k:]].mean()),
            'L_res': pear(-np.maximum(np.quantile(rp, 0.3) - rp, 0), e), 'e1r': 1e4 * float(ey[np.argsort(rp)[:k]].mean()), 'n': n}


def eval_spec(name):
    rows = []
    for b in S.IS_BLOCKS + [S.OOS]:
        sl = []
        for runs in SPECS[name]:
            ps = [S.member(m, b) for m in runs]
            if any(p is None for p in ps): sl = None; break
            sl.append(ps[0] if len(ps) == 1 else zs(pd.concat(ps, axis=1).dropna().mean(1)))
        if sl is None: print('skip', name, b, flush=True); continue
        e = pd.concat(sl, axis=1).dropna().mean(1)
        for t in np.sort(e.index.get_level_values(0).unique())[::5]:
            g = e.loc[t]; j = g.index.to_numpy(); p = g.to_numpy(); u = S.univ[t, j]; j, p = j[u], p[u]
            y = S.Y10[t, j]; m = np.isfinite(y)
            if m.sum() < 100: continue
            j, p, y = j[m], p[m], y[m]
            rows.append({'var': name, 'block': b, 't': int(t), **hinge_scores(p, y, design(t, j))})
    return pd.DataFrame(rows)


def mbb_se(d, L=4, B=4000, seed=0):
    """s.e. of the mean of a weekly series by a moving-block bootstrap (blocks of L consecutive weeks)."""
    d = np.asarray(d, float); n = len(d); rng = np.random.default_rng(seed); k = int(np.ceil(n / L))
    st = rng.integers(0, n - L + 1, size=(B, k)); idx = (st[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :n]
    return float(d[idx].mean(1).std(ddof=1))


def contrast(w, a, r, per):
    sel = w.block.isin(S.IS_BLOCKS) if per == 'IS' else w.block == S.OOS
    x = w[sel & (w['var'] == a)].set_index(['block', 't'])[METRICS]; y = w[sel & (w['var'] == r)].set_index(['block', 't'])[METRICS]
    dl = (x - y).dropna().sort_index(level='t'); bd = dl.groupby('block').mean(); out = []
    for k in METRICS:
        se = mbb_se(dl[k]) if len(dl) > 20 else np.nan
        out.append({'pair': f'{a}-{r}', 'period': per, 'metric': k, 'mean': dl[k].mean(), 'se_mbb4': se, 't_mbb4': dl[k].mean() / se if se else np.nan,
                    'blocks_pos': int((bd[k] > 0).sum()), 'blocks': len(bd), 'weeks': len(dl),
                    'corr_w_nic': dl[k].corr(dl['nic']), 'corr_w_head': dl[k].corr(dl['head_ic'])})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    with Pool(12) as pool: w = pd.concat(pool.map(eval_spec, list(SPECS)))
    w.to_csv(OUT / 'weekly.csv.gz', index=False)
    IS = w[w.block.isin(S.IS_BLOCKS)]
    print('== in-sample means'); print(IS.groupby('var')[METRICS].mean().round(4).to_string())
    print('\n== in-sample weekly std'); print(IS.groupby('var')[METRICS].std().round(4).loc[['CAND', 'NEU4']].to_string())
    print('\n== weekly correlation between the metrics (CAND, in-sample)'); print(IS[IS['var'] == 'CAND'][METRICS].corr().round(2).to_string())
    print('\n== 2026H2X means (record only)'); print(w[w.block == S.OOS].groupby('var')[METRICS].mean().round(4).to_string())
    nul = pd.DataFrame([r for a, b in NULL for r in contrast(w, a, b, 'IS')]); nul.to_csv(OUT / 'noise.csv', index=False)
    noise = nul.groupby('metric')['mean'].apply(lambda v: v.abs().max()); se0 = nul.groupby('metric')['se_mbb4'].mean()
    print('\n== seed-only swaps of the dDMV slot'); print(nul[['pair', 'metric', 'mean', 'se_mbb4', 'blocks_pos']].round(5).to_string(index=False))
    print('\nNOISE:', noise.round(5).to_dict()); print('mean s.e. (mbb4) of a seed-only weekly difference:', se0.round(5).to_dict())
    c = pd.DataFrame([r for a, b in PAIRS for per in ('IS', 'OOS') for r in contrast(w, a, b, per)]); c.to_csv(OUT / 'contrasts.csv', index=False)
    ci = c[c.period == 'IS']
    print('\n== known contrasts, in-sample: mean difference'); print(ci.pivot(index='pair', columns='metric', values='mean')[METRICS].round(4).to_string())
    print('\n== t (mbb4)'); print(ci.pivot(index='pair', columns='metric', values='t_mbb4')[METRICS].round(1).to_string())
    print('\n== half-years with a positive difference'); print(ci.pivot(index='pair', columns='metric', values='blocks_pos')[METRICS].to_string())
    print('\n== weekly correlation of each metric\'s difference with the nic difference'); print(ci.pivot(index='pair', columns='metric', values='corr_w_nic')[METRICS].round(2).to_string())
    print('\n== ... with the head_ic difference'); print(ci.pivot(index='pair', columns='metric', values='corr_w_head')[METRICS].round(2).to_string())
    g = ci.pivot(index='pair', columns='metric', values='mean'); cw = ci.pivot(index='pair', columns='metric', values='corr_w_nic')
    for h in ('H_res', 'H_raw'):
        same = bool(((np.sign(g[h]) == np.sign(g['nic'])) & (cw[h] >= 0.9)).all())
        opp = g[np.sign(g['nic']) != np.sign(g['head_ic'])]
        print(f'\n{h}: rescaled neutral IC by the rule: {same};  contrasts where nic and head_ic disagree: {len(opp)}, '
              f'H sides with head_ic in {int((np.sign(opp[h]) == np.sign(opp["head_ic"])).sum())}, with nic in {int((np.sign(opp[h]) == np.sign(opp["nic"])).sum())}')


if __name__ == '__main__':
    main()
