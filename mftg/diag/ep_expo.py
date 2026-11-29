
import sys, json, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, '/home/ivenwu/projects/MFTG/mftg'); sys.argv = ['x']
import sig_eval as S
R = Path('/home/ivenwu/projects/MFTG/runs/mftg'); BL = S.IS_BLOCKS + [S.OOS]
def expo(run, blk):
    f = R / run / f'{blk}_pred.npz'
    if not f.exists(): return []
    z = np.load(f); logs = json.loads((R / run / f'{blk}_log.json').read_text()); fd = z['feature_date']; st = z['stock']; P = z['seed_preds']
    t_of = np.array([S.tpos[int(d)] for d in np.unique(fd)]); days = np.unique(fd)[::5]; out = []
    for k, lg in enumerate(logs):
        acc = []
        for d in days:
            m = fd == d; t = S.tpos[int(d)]; j = st[m]; p = P[k][m]; u = S.univ[t, j]; j, p = j[u], p[u]
            if len(j) < 500: continue
            sty = np.nan_to_num(np.asarray(S.STY[t, j, :], dtype=float)); zz = lambda v: (v - v.mean()) / (v.std() + 1e-12)
            top = np.argsort(p)[-len(j) // 10:]; y = S.Y10[t, j]; ok = np.isfinite(y)
            acc.append([zz(sty[:, 1])[top].mean(), zz(sty[:, 2])[top].mean(), zz(sty[:, 3])[top].mean(), zz(sty[:, 0])[top].mean(),
                        S.ric(p, sty[:, 1]), (y[top][ok[top]].mean() - y[ok].mean()) if ok.sum() > 100 else np.nan, S.ric(p[ok], y[ok]) if ok.sum() > 100 else np.nan])
        a = np.nanmean(np.array(acc), 0)
        out.append({'run': run, 'block': blk, 'seed': lg['seed'], 'ep': lg['best_epoch'], 'val_ic': lg.get('val_ic'), 'top_vol': a[0], 'top_liq': a[1], 'top_mom': a[2], 'top_beta': a[3], 'corr_vol': a[4], 'top_ex': a[5] * 25.2, 'ic': a[6]})
    return out
rows = []
for run in ['mach/Daily-Neu', 'mach/H256', 'mach/H256_s2', 'mach/C800', 'mach/C800_s2', 'mach/dDMV', 'Daily-Neu', 'Daily-Neu-H256', 'Daily-Neu-CSI800', 'ms/H256_s2', 'ms/C800_s2']:
    for b in BL: rows += expo(run, b)
d = pd.DataFrame(rows); d.to_csv('/home/ivenwu/projects/MFTG/runs/mftg/_sig_eval/mach_main/seed_expo.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
new = d[d.run.str.startswith('mach/') & (d.run != 'mach/dDMV')]
print('== plain daily members (new runs): best_epoch and top-decile vol exposure per block (mean over seeds / runs)')
print(new.groupby('block').agg(ep_mean=('ep', 'mean'), ep_min=('ep', 'min'), ep_max=('ep', 'max'), top_vol=('top_vol', 'mean'), top_mom=('top_mom', 'mean'), top_beta=('top_beta', 'mean'), n=('ep', 'size')).round(2).to_string())
print('== corr(best_epoch, top exposure) across seeds: overall and within block (block means removed)')
for c in ('top_vol', 'top_liq', 'top_mom', 'top_beta', 'corr_vol'):
    wb = new[c] - new.groupby('block')[c].transform('mean'); we = new.ep - new.groupby('block').ep.transform('mean')
    print(f'  {c:9s} overall {np.corrcoef(new.ep, new[c])[0, 1]:+.2f} | within-block {np.corrcoef(we, wb)[0, 1]:+.2f} | within IS blocks only {np.corrcoef(we[new.block != "2026H2X"], wb[new.block != "2026H2X"])[0, 1]:+.2f}')
print('== per seed, blocks 2025H2 / 2026H1 / 2026H2X (new plain daily runs + dDMV)')
print(d[d.run.str.startswith('mach/') & d.block.isin(['2025H2', '2026H1', '2026H2X'])].sort_values(['block', 'run', 'seed'])[['run', 'block', 'seed', 'ep', 'top_vol', 'top_liq', 'top_mom', 'top_beta', 'top_ex', 'ic']].round(2).to_string(index=False))
print('== long-trained seeds in older blocks (ep >= 10, IS blocks before 2026H1) vs short-trained in the same block')
o = new[~new.block.isin(['2026H1', '2026H2X'])]; print(o.assign(long=o.ep >= 10).groupby('long')[['ep', 'top_vol', 'top_liq', 'top_mom', 'top_beta', 'top_ex']].mean().round(2).to_string(), '| n', o.assign(long=o.ep >= 10).groupby('long').size().to_dict())
print(o[o.ep >= 10][['run', 'block', 'seed', 'ep', 'top_vol', 'top_mom', 'top_beta', 'top_ex']].round(2).to_string(index=False))
print('== same seed, different epoch (new vs old run)')
for new_r, old_r, blk, seed in [('mach/Daily-Neu', 'Daily-Neu', '2023H1', 7), ('mach/H256', 'Daily-Neu-H256', '2025H2', 7), ('mach/H256', 'Daily-Neu-H256', '2025H2', 42), ('mach/C800', 'Daily-Neu-CSI800', '2026H2X', 11), ('mach/C800', 'Daily-Neu-CSI800', '2024H1', 11), ('mach/C800', 'Daily-Neu-CSI800', '2026H1', 11), ('mach/Daily-Neu', 'Daily-Neu', '2026H1', 11), ('mach/Daily-Neu', 'Daily-Neu', '2026H2X', 11), ('mach/H256', 'Daily-Neu-H256', '2022H2', 11)]:
    x = d[(d.run.isin([new_r, old_r])) & (d.block == blk) & (d.seed == seed)][['run', 'block', 'seed', 'ep', 'top_vol', 'top_liq', 'top_mom', 'top_beta', 'top_ex', 'ic']]; print(x.round(2).to_string(index=False, header=False))
