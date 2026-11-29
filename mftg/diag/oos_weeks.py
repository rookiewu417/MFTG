
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/ivenwu/projects/MFTG/mftg'); sys.argv = ['x']
import sig_eval as S
S.IS_BLOCKS = []
M = '_merge/mach/'
specs = {'NEU4': ['mach/Daily-Neu', 'mach/H256', 'mach/C800', 'mach/Full-Neu'], 'CAND': [M + 'dDMV9', M + 'H256_6', M + 'C800_6', 'mach/fVOLf'], 'CAND-C': [M + 'dDMV9', M + 'H256_6', 'mach/fVOLf'],
         'm_F': ['mach/Full-Neu'], 'm_fVOL3': ['mach/fVOLf'], 'm_dDMV9': [M + 'dDMV9'], 'm_D': ['mach/Daily-Neu'], 'm_H6': [M + 'H256_6'], 'm_C6': [M + 'C800_6'], 'm_H': ['mach/H256'], 'm_C': ['mach/C800']}
w = pd.concat([S.eval_ens((n, m, None))['week'] for n, m in specs.items()], ignore_index=True)
w['date'] = S.dint[w.t.to_numpy()]; w['part'] = np.where(w.date <= 20260910, 'A 07-01..09-10', 'B after 09-10')
pd.set_option('display.width', 250)
for c in ('ic', 'nic', 'head_ic'):
    p = w.pivot(index='date', columns='ens', values=c)[list(specs)]
    if c != 'head_ic': print('== weekly', c); print(p[['NEU4', 'CAND', 'CAND-C', 'm_F', 'm_fVOL3', 'm_dDMV9']].round(3).to_string())
    part = np.where(p.index <= 20260910, 'A (11 wk, to 09-10)', 'B (after 09-10)')
    print('== mean', c, 'by part'); print(p.groupby(part).mean().round(4).T.to_string()); print('n per part', pd.Series(part).value_counts().to_dict())
    for e in ('CAND', 'CAND-C'):
        d = p[e] - p['NEU4']
        for nm, k in (('A', p.index <= 20260910), ('B', p.index > 20260910), ('all', p.index > 0)):
            x = d[k]; print(f'   {c} {e}-NEU4 part {nm}: mean {x.mean():+.4f} se {x.std(ddof=1) / np.sqrt(len(x)):.4f} t {x.mean() / (x.std(ddof=1) / np.sqrt(len(x))):+.2f} wins {(x > 0).sum()}/{len(x)}')
w.to_csv('/home/ivenwu/projects/MFTG/runs/mftg/_sig_eval/mach_main/oos_weekly.csv', index=False)
