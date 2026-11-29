
import sys, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import head_diag as H
S = H.S; S.IS_BLOCKS = []
specs = {}
for m in ('Daily-Neu', 'H256', 'C800', 'dDMV'):
    specs[f'{m}|mach(GPU)'] = [f'mach/{m}']
    for t in ('same', 'fit2026H1', 'fit2025H2', 'fit2025H1'): specs[f'{m}|{t}'] = [f'_xfit/{m}_{t}']
# NEU4-like ensembles from earlier fits (plain daily members replaced; Full-Neu as trained)
for t in ('same', 'fit2026H1', 'fit2025H2', 'fit2025H1'): specs[f'NEU4d|{t}'] = [f'_xfit/Daily-Neu_{t}', f'_xfit/H256_{t}', f'_xfit/C800_{t}', 'mach/Full-Neu']
w = pd.concat([H.run((n, m)) for n, m in specs.items()], ignore_index=True)
w['per'] = np.where(w.date <= 20260910, 'A', 'B'); w.to_csv('/home/ivenwu/projects/MFTG/runs/mftg/_sig_eval/mach_main/xfit_weekly.csv', index=False)
pd.set_option('display.width', 250)
g = w.groupby(['ens', 'per']).agg(ic=('ic', 'mean'), nic=('nic', 'mean'), head=('head_raw', 'mean'), head_res=('head_res', 'mean'), top=('top_raw', lambda v: v.mean() * 25.2), top_res=('top_res', lambda v: v.mean() * 25.2), bot=('bot_raw', lambda v: v.mean() * 25.2),
                                   tvol=('top_vol', 'mean'), tliq=('top_liq', 'mean'), tmom=('top_mom', 'mean'), tsize=('top_size', 'mean'), tbeta=('top_beta', 'mean'), r2=('r2', 'mean')).unstack('per').round(3)
print(g.loc[list(specs)].to_string())
a = w.groupby('ens')[['ic', 'nic', 'head_raw']].mean().round(3).loc[list(specs)]; print(a.T.to_string())
# sanity: same-fit CPU predictions vs the GPU ones
for m in ('Daily-Neu', 'H256', 'C800', 'dDMV'):
    x = np.load(f'/home/ivenwu/projects/MFTG/runs/mftg/mach/{m}/2026H2X_pred.npz'); y = np.load(f'/home/ivenwu/projects/MFTG/runs/mftg/_xfit/{m}_same/2026H2X_pred.npz')
    print(m, 'same-fit CPU vs GPU pred corr', round(float(np.corrcoef(x['pred'], y['pred'])[0, 1]), 5), x['pred'].shape == y['pred'].shape)
