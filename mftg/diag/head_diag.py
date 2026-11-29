
"""Long-side diagnosis of the mach retrain: per week and ensemble, raw / style / residual parts of the score at the top."""
import sys, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, '/home/ivenwu/projects/MFTG/mftg'); sys.argv = ['x']
import sig_eval as S
M = '_merge/mach/'
SPECS = {'NEU4': ['mach/Daily-Neu', 'mach/H256', 'mach/C800', 'mach/Full-Neu'], 'CAND': [M + 'dDMV9', M + 'H256_6', M + 'C800_6', 'mach/fVOLf'],
         'CAND-C': [M + 'dDMV9', M + 'H256_6', 'mach/fVOLf'], 'RISK2': [M + 'dDMV9', 'mach/fVOLf'],
         'm_D': ['mach/Daily-Neu'], 'm_H6': [M + 'H256_6'], 'm_C6': [M + 'C800_6'], 'm_F': ['mach/Full-Neu'], 'm_dDMV9': [M + 'dDMV9'], 'm_fVOL3': ['mach/fVOLf']}
def dec(score, y, top=True, q=0.1):
    k = max(int(len(y) * q), 1); o = np.argsort(score); return y[o[-k:]].mean() - y.mean() if top else y[o[:k]].mean() - y.mean()
def head(score, y, q=0.3):
    k = int(len(y) * q); o = np.argsort(score)[-k:]; return S.ric(score[o], y[o])
def run(a):
    name, members = a; rows = []
    for b in S.IS_BLOCKS + [S.OOS]:
        e = S.ensemble(members, b)
        if e is None: continue
        for t in np.sort(e.index.get_level_values(0).unique())[::5]:
            g = e.loc[t]; j = g.index.to_numpy(); p = g.to_numpy(); u = S.univ[t, j]; j, p = j[u], p[u]
            y = S.Y10[t, j]; m = np.isfinite(y)
            if m.sum() < 100: continue
            j, p, y = j[m], p[m], y[m]; X = S.design(t, j); zp = S.zrank(p); r = S.resid(zp, X); f = zp - r
            sty = np.nan_to_num(np.asarray(S.STY[t, j, :], dtype=float)); lm = S.LMV[t, j]; lm = np.where(np.isfinite(lm), lm, np.nanmean(lm))
            k = max(len(y) // 10, 1); top = np.argsort(p)[-k:]
            z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
            rows.append({'ens': name, 'block': b, 't': t, 'date': int(S.dint[t]), 'n': len(y), 'mkt': y.mean(), 'ic': S.ric(p, y), 'nic': S.ric(r, y), 'sic': S.ric(f, y),
                         'head_raw': head(p, y), 'head_res': head(r, y), 'top_raw': dec(p, y), 'bot_raw': dec(p, y, False), 'top_res': dec(r, y), 'bot_res': dec(r, y, False),
                         'top_sty': dec(f, y), 'bot_sty': dec(f, y, False), 'r2': f.var() / zp.var(),
                         'ic_size': S.ric(lm, y), 'ic_beta': S.ric(sty[:, 0], y), 'ic_vol': S.ric(sty[:, 1], y), 'ic_liq': S.ric(sty[:, 2], y), 'ic_mom': S.ric(sty[:, 3], y),
                         'top_vol': z(sty[:, 1])[top].mean(), 'top_liq': z(sty[:, 2])[top].mean(), 'top_size': z(lm)[top].mean(), 'top_mom': z(sty[:, 3])[top].mean(), 'top_beta': z(sty[:, 0])[top].mean()})
    return pd.DataFrame(rows)
if __name__ == '__main__':
    with Pool(5) as pool: w = pd.concat(pool.map(run, list(SPECS.items())), ignore_index=True)
    w['part'] = np.where(w.block != '2026H2X', w.block, np.where(w.date <= 20260910, 'OOS-A', 'OOS-B'))
    w.to_csv('/home/ivenwu/projects/MFTG/runs/mftg/_sig_eval/mach_main/head_weekly.csv.gz', index=False)
    print('rows', len(w), w.groupby('ens').size().to_dict())
