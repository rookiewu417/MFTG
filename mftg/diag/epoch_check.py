"""Check of an outside analysis (2026-11-29) of the early-stop criterion, with saved predictions only.
(a) in-sample, per seed: best_epoch vs IC, style-neutral IC, head IC (top 30% by score), residual head IC; within-block correlations.
(b) the 2025H2 refit checkpoints were trained on labels up to 2025-06-30, the same data as the first-stage fit of 2026H2X, and
    predicted its whole validation year (2025H2 test window + _xfit lag1 of 2026H1). Across seeds: training length (2025H2
    best_epoch) vs candidate early-stop metrics on that year: raw RankIC, RankIC vs the industry + size neutral label, style-neutral IC.
usage: pixi run python -W ignore mftg/diag/epoch_check.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import ndtri
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.argv = ['x']
import sig_eval as S
R = Path('/home/ivenwu/projects/MFTG/runs/mftg')
GROUPS = {'plain': ['Daily-Neu', 'H256', 'H256_s2'], 'C800': ['C800', 'C800_s2'], 'dDMV': ['dDMV', 'dDMV_s2', 'dDMV_s3']}
def day_metrics(t, j, p):
    u = S.univ[t, j]; j, p = j[u], p[u]; y = S.Y10[t, j]; m = np.isfinite(y); j, p, y = j[m], p[m], y[m]
    if len(j) < 500: return None
    X = S.design(t, j); X1 = X[:, :-4]; zp = S.zrank(p); r = S.resid(zp, X)
    g = ndtri((S.rank(y) - 0.5) / len(y)); z1 = S.resid((g - g.mean()) / g.std(), X1)
    k = int(len(y) * 0.3); top = np.argsort(p)[-k:]; topr = np.argsort(r)[-k:]
    return [S.ric(p, y), S.ric(p, z1), S.ric(r, y), S.ric(p[top], y[top]), S.ric(r[topr], y[topr])]
def seed_rows(z, rows_days):
    fd = z['feature_date']; st = z['stock']; P = z['seed_preds']; out = []
    for k in range(len(P)):
        acc = [day_metrics(S.tpos[int(d)], st[fd == d], P[k][fd == d]) for d in rows_days]
        out.append(np.nanmean(np.array([a for a in acc if a is not None]), 0))
    return out
cols = ['ic', 'ic_z1', 'nic', 'head', 'head_res']
# (a) in-sample
rows = []
for gname, runs in GROUPS.items():
    for run in runs:
        for b in S.IS_BLOCKS:
            z = np.load(R / 'mach' / run / f'{b}_pred.npz'); logs = json.loads((R / 'mach' / run / f'{b}_log.json').read_text())
            days = np.unique(z['feature_date'])[::5]
            for lg, v in zip(logs, seed_rows(z, days)): rows.append({'group': gname, 'run': run, 'block': b, 'seed': lg['seed'], 'ep': lg['best_epoch'], **dict(zip(cols, v))})
a = pd.DataFrame(rows); a.to_csv(R / '_sig_eval/mach_main/epoch_check_is.csv', index=False)
pd.set_option('display.width', 220)
print('== (a) in-sample, per seed, within-block (group x block demeaned) correlation with best_epoch')
for gname in GROUPS:
    x = a[a.group == gname].copy(); g = x.groupby('block')
    for c in cols + ['ep']: x['d_' + c] = x[c] - g[c].transform('mean')
    print(f'  {gname:6s} n={len(x):3d}', ' | '.join(f'{c} {np.corrcoef(x.d_ep, x["d_" + c])[0, 1]:+.2f}' for c in cols))
    x['bucket'] = pd.cut(x.ep, [0, 3, 6, 9, 99], labels=['1-3', '4-6', '7-9', '10+'])
    print(x.groupby('bucket', observed=True)[['d_ic', 'd_nic', 'd_head', 'd_head_res']].mean().round(4).assign(n=x.groupby('bucket', observed=True).size()).to_string())
# (b) 2026H2X validation year with the 2025H2 checkpoints
rows = []
for gname, runs in GROUPS.items():
    for run in runs:
        z1 = np.load(R / 'mach' / run / '2025H2_pred.npz'); z2 = np.load(R / '_xfit' / f'{run}_lag1' / '2026H1_pred.npz')
        logs = json.loads((R / 'mach' / run / '2025H2_log.json').read_text()); l2 = json.loads((R / '_xfit' / f'{run}_lag1' / '2026H1_log.json').read_text())
        assert [x['seed'] for x in logs] == [x['seed'] for x in l2]
        v1 = seed_rows(z1, np.unique(z1['feature_date'])[::3]); v2 = seed_rows(z2, np.unique(z2['feature_date'])[::3])
        for lg, p, q in zip(logs, v1, v2): rows.append({'group': gname, 'run': run, 'seed': lg['seed'], 'ep': lg['best_epoch'], **dict(zip(cols, (p + q) / 2))})
b = pd.DataFrame(rows); b.to_csv(R / '_sig_eval/mach_main/epoch_check_val26.csv', index=False)
print('== (b) 2026H2X validation year (2025-07..2026-06), 2025H2 refit checkpoints: corr(training length, metric) across seeds')
for gname in GROUPS:
    x = b[b.group == gname]; print(f'  {gname:6s} n={len(x)}', ' | '.join(f'{c} {np.corrcoef(x.ep, x[c])[0, 1]:+.2f}' for c in cols))
print(b.sort_values(['group', 'ep']).round(4).to_string(index=False))
