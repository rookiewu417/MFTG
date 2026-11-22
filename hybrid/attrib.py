"""Which factor group carries the new information of a hybrid member (runs from the project mirror,
MFTG_OUT=$PWD/build; same ensembles / weekly cross-sections / universe as mftg/sig_eval.py).

Each week: inc = ranked score of TARGET residualised on the reference ensemble + industry dummies + size + 4 styles
(= the part whose RankIC is sig_eval's incremental IC). For each factor group g (columns of the packed factors,
residualised on the same regressors), inc is regressed on the group with 2-fold cross-fitting over stocks (fit on one random
half, predict the other), so groups of different size compare fairly:
  r2_cv   out-of-sample share of inc's variance the group explains
  ic_cv   RankIC with y10 of the group's cross-fitted part of inc (how much of the increment's predictive power it spans)
  ic_inc  RankIC of inc itself (= incremental IC)
usage: python hybrid/attrib.py --target _merge/hF278_9 --ref _merge/dDMV9+_merge/H256_6+_merge/fVOL9 --out DIR
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path.cwd() / 'mftg'))
from sig_eval import ensemble, design, resid, zrank, ric, univ, Y10, IS_BLOCKS, OOS

W = Path(os.environ.get('MFTG_HYBRID', 'build/hybrid'))
G = {}


def init(groups):
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    G['X'] = np.load(W / 'pack' / 'extra.npy', mmap_mode='r'); G['groups'] = groups


def cv_fit(F, z, rng, lam=1e-3):
    """2-fold cross-fitted ridge prediction of z from F (rows = stocks)."""
    n, k = F.shape; half = rng.permutation(n) < n // 2; out = np.empty(n)
    for a, b in [(half, ~half), (~half, half)]:
        A = F[a]; w = np.linalg.solve(A.T @ A / a.sum() + lam * np.eye(k), A.T @ z[a] / a.sum()); out[b] = F[b] @ w
    return out


def run_block(args):
    b, target, ref = args
    h = ensemble(target, b); r = ensemble(ref, b)
    if h is None or r is None: return []
    rng = np.random.default_rng(0); rows = []
    for t in np.sort(h.index.get_level_values(0).unique())[::5]:
        g = h.loc[t]; j = g.index.to_numpy(); p = g.to_numpy(); u = univ[t, j]; j, p = j[u], p[u]
        y = Y10[t, j]; rr = r.reindex(pd.MultiIndex.from_arrays([np.full(len(j), t), j])).to_numpy()
        m = np.isfinite(y) & np.isfinite(rr)
        if m.sum() < 300: continue
        j, p, y, rr = j[m], p[m], y[m], rr[m]
        Xr = np.column_stack([design(t, j), zrank(rr)])
        inc = resid(zrank(p), Xr); sst = inc @ inc
        Fall = np.asarray(G['X'][t], np.float64)[j]
        row = {'block': b, 't': t, 'ic_inc': ric(inc, y)}
        for name, cols in G['groups'].items():
            F = Fall[:, cols]; F = F - Xr @ np.linalg.lstsq(Xr, F, rcond=None)[0]          # factor part not in the reference / styles
            fit = cv_fit(F, inc, rng)
            row[f'r2_{name}'] = 1 - ((inc - fit) @ (inc - fit)) / sst; row[f'ic_{name}'] = ric(fit, y)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True); ap.add_argument('--ref', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--groups', default=str(W / 'panel' / 'groups')); ap.add_argument('--jobs', type=int, default=9)
    a = ap.parse_args()
    names = json.loads((W / 'pack' / 'extra_names.json').read_text()); pos = {n: i for i, n in enumerate(names)}
    groups = {}
    for g in ['daily', 'intra', 'ext', 'mkt']:
        groups[g] = np.array([pos[n] for n in (Path(a.groups) / f'keep_{g}.txt').read_text().split()])
    groups['all'] = np.arange(len(names))
    blocks = IS_BLOCKS + [OOS]
    with Pool(a.jobs, initializer=init, initargs=(groups,)) as pool:
        rows = sum(pool.map(run_block, [(b, a.target.split('+'), a.ref.split('+')) for b in blocks]), [])
    d = pd.DataFrame(rows); od = Path(a.out); od.mkdir(parents=True, exist_ok=True); d.to_csv(od / 'attrib_weekly.csv', index=False)
    num = [c for c in d.columns if c not in ('block', 't')]
    d['part'] = np.where(d.block == OOS, 'OOS', 'IS')
    sm = d.groupby('part')[num].mean().T; sm['t_IS'] = d[d.part == 'IS'][num].mean() / d[d.part == 'IS'][num].std() * np.sqrt((d.part == 'IS').sum())
    sm.to_csv(od / 'attrib_summary.csv'); pd.set_option('display.width', 200)
    print('groups:', {k: len(v) for k, v in groups.items()}); print(sm.round(4).to_string())
    print(d[d.part == 'IS'].groupby('block')[[c for c in num if c.startswith('ic_')]].mean().round(4).to_string())


if __name__ == '__main__':
    main()
