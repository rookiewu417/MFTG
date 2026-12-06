"""How the style part is removed matters: three ways to form the style-free signal of an existing ensemble.  Zero-GPU, existing predictions.

Written 2026-12-06 after the first seed set of the factor arms (arm_eval.py) showed that projecting every member off industry + 14 styles BEFORE
averaging lifts the right-tail metrics far more than any new member did.  Descriptive: no rule, nothing is adopted from this script.
  rank         the ensemble as it is (mean of z-scored members); the metrics rank the score and take the residual of the rank   (= sig_eval / arm_eval)
  ens_proj     the ensemble's z-score projected off the design, then the same metrics       (isolates 'residual of the score' vs 'residual of the rank')
  member_proj  every member projected, re-standardised, then averaged                        (adds equal weights for the members' style-free parts)
for CAND and NEU4, the contrast CAND - NEU4 inside each form, and each form against 'rank'.  Metrics and design as in arm_eval.py (14 styles).
Usage: pixi run python -W ignore mftg/diag/proj_form.py   -> runs/mftg/_sig_eval/proj_form/
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')     # one BLAS thread per pool worker: 9 workers x 12 threads made these scripts 30x slower
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_eval as AE
HE, S = AE.HE, AE.S
OUT = S.RUNS / '_sig_eval' / 'proj_form'
ENS = {'CAND': [m[0] for m in AE.CAND], 'NEU4': ['mach/Daily-Neu', 'mach/H256', 'mach/C800', 'mach/Full-Neu']}
FORMS = ['rank', 'ens_proj', 'member_proj']


def proj(s):
    out = []
    for t, g in s.groupby(level=0):
        j = g.index.get_level_values(1).to_numpy(); X = HE.design(t, j); p = g.to_numpy()
        out.append(pd.Series(p - X @ np.linalg.lstsq(X, p, rcond=None)[0], index=g.index))
    return pd.concat(out)


def ev(a):
    ens, form = a; rows = []
    for b in S.IS_BLOCKS + [S.OOS]:
        ps = [S.member(m, b) for m in ENS[ens]]
        d = pd.concat(ps, axis=1).dropna()
        if form == 'member_proj': d = pd.concat([HE.zs(proj(d.iloc[:, i])) for i in range(d.shape[1])], axis=1)
        e = d.mean(1)
        if form == 'ens_proj': e = proj(e)
        for t in np.sort(e.index.get_level_values(0).unique())[::5]:
            g = e.loc[t]; j = g.index.to_numpy(); p = g.to_numpy(); u = S.univ[t, j]; j, p = j[u], p[u]
            y = S.Y10[t, j]; m = np.isfinite(y)
            if m.sum() < 100: continue
            j, p, y = j[m], p[m], y[m]; vol = np.asarray(S.STY[t, j, 1], dtype=float); vol = (vol - np.nanmean(vol)) / (np.nanstd(vol) + 1e-12)
            rows.append({'var': f'{ens}|{form}', 'block': b, 't': int(t), **HE.hinge_scores(p, y, HE.design(t, j)), 'top_vol': float(np.nanmean(vol[np.argsort(p)[-(len(p) // 10):]]))})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True); pd.set_option('display.width', 250)
    with Pool(6) as pool: w = pd.concat(pool.map(ev, [(e, f) for e in ENS for f in FORMS]))
    w.to_csv(OUT / 'weekly.csv.gz', index=False); M = AE.METRICS
    print('== in-sample means'); print(w[w.block.isin(S.IS_BLOCKS)].groupby('var')[M].mean().round(4).to_string())
    print('\n== 2026H2X means (record only)'); print(w[w.block == S.OOS].groupby('var')[M].mean().round(4).to_string())
    pairs = [(f'{e}|{f}', f'{e}|rank') for e in ENS for f in FORMS[1:]] + [(f'{e}|member_proj', f'{e}|ens_proj') for e in ENS] + [(f'CAND|{f}', f'NEU4|{f}') for f in FORMS]
    c = pd.DataFrame([r for a, b in pairs for per in ('IS', 'OOS') for r in HE.contrast(w, a, b, per)]); c.to_csv(OUT / 'contrasts.csv', index=False)
    for per in ('IS', 'OOS'):
        ci = c[c.period == per]
        for title, col, nd in [('mean difference', 'mean', 4), ('t (mbb4)', 't_mbb4', 1), ('half-years positive', 'blocks_pos', 0)]:
            if per == 'OOS' and col != 'mean': continue
            print(f'\n== {per} contrasts: {title}'); print(ci.pivot(index='pair', columns='metric', values=col)[M].loc[[f'{a}-{r}' for a, r in pairs]].round(nd).to_string())
