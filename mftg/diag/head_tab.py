
import numpy as np, pandas as pd
w = pd.read_csv('/home/ivenwu/projects/MFTG/runs/mftg/_sig_eval/mach_main/head_weekly.csv.gz')
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40); A = 25.2
w['per'] = np.where(w.part.str.startswith('OOS'), w.part, 'IS')
order = ['NEU4', 'CAND', 'CAND-C', 'RISK2', 'm_D', 'm_H6', 'm_C6', 'm_F', 'm_dDMV9', 'm_fVOL3']
print('== 1. by period (IS 197 wk / OOS-A 11 / OOS-B 7): IC parts and head IC')
g = w.groupby(['ens', 'per'])[['ic', 'nic', 'sic', 'head_raw', 'head_res']].mean().unstack('per').round(3).loc[order]; print(g.to_string())
print('== 2. annualised top / bottom decile excess (y10): raw score, style part, residual')
t = (w.groupby(['ens', 'per'])[['top_raw', 'top_sty', 'top_res', 'bot_raw', 'bot_sty', 'bot_res']].mean() * A).unstack('per').round(2).loc[order]; print(t.to_string())
print('== 3. style ICs (same for every ensemble) and market by period / half-year')
s = w[w.ens == 'NEU4'].groupby('part')[['mkt', 'ic_size', 'ic_beta', 'ic_vol', 'ic_liq', 'ic_mom']].mean().round(3); s['n'] = w[w.ens == 'NEU4'].groupby('part').size(); print(s.to_string())
print('== 4. NEU4 / CAND by half-year: head_raw, head_res, top_raw, top_res (annualised)')
for e in ('NEU4', 'CAND'):
    x = w[w.ens == e].groupby('part').agg(head_raw=('head_raw', 'mean'), head_res=('head_res', 'mean'), top_raw=('top_raw', lambda v: v.mean() * A), top_sty=('top_sty', lambda v: v.mean() * A), top_res=('top_res', lambda v: v.mean() * A), r2=('r2', 'mean'), top_vol=('top_vol', 'mean'), top_liq=('top_liq', 'mean'), top_size=('top_size', 'mean')).round(3); print(e); print(x.to_string())
print('== 5. IS weeks: regress weekly metrics on style ICs (NEU4, CAND); predict OOS')
for e in ('NEU4', 'CAND', 'm_dDMV9', 'm_D'):
    x = w[w.ens == e]; IS = x.per == 'IS'; cols = ['ic_size', 'ic_beta', 'ic_vol', 'ic_liq', 'ic_mom', 'mkt']
    X = np.column_stack([np.ones(IS.sum())] + [x.loc[IS, c] for c in cols])
    for yv in ('head_raw', 'top_raw', 'head_res', 'top_res'):
        b, *_ = np.linalg.lstsq(X, x.loc[IS, yv], rcond=None); fit = X @ b; r2 = 1 - ((x.loc[IS, yv] - fit) ** 2).sum() / ((x.loc[IS, yv] - x.loc[IS, yv].mean()) ** 2).sum()
        out = []
        for p in ('OOS-A', 'OOS-B'):
            k = x.per == p; Xo = np.column_stack([np.ones(k.sum())] + [x.loc[k, c] for c in cols]); out.append((round(float(x.loc[k, yv].mean()), 4), round(float((Xo @ b).mean()), 4)))
        print(f'  {e:8s} {yv:9s} IS R2 {r2:.2f} | coef vol {b[3]:+.2f} liq {b[4]:+.2f} size {b[1]:+.2f} mom {b[5]:+.2f} mkt {b[6]:+.2f} | OOS-A actual/pred {out[0]} | OOS-B actual/pred {out[1]}')
print('== 6. IS weeks sorted by ic_vol quintile (1 = high-vol stocks win most): head metrics, NEU4 / CAND')
x = w[(w.ens == 'NEU4') & (w.per == 'IS')].copy(); x['q'] = pd.qcut(x.ic_vol, 5, labels=False) + 1; qmap = dict(zip(x.t, x.q)); edges = x.groupby('q').ic_vol.agg(['min', 'max']).round(3)
for e in ('NEU4', 'CAND'):
    y = w[(w.ens == e) & (w.per == 'IS')].copy(); y['q'] = y.t.map(qmap)
    print(e); print(pd.concat([edges, y.groupby('q').agg(ic=('ic', 'mean'), nic=('nic', 'mean'), head_raw=('head_raw', 'mean'), head_res=('head_res', 'mean'), top_raw=('top_raw', lambda v: v.mean() * A), top_res=('top_res', lambda v: v.mean() * A), n=('ic', 'size'))], axis=1).round(3).to_string())
o = w[(w.ens == 'NEU4') & (w.per != 'IS')][['date', 'per', 'mkt', 'ic_vol', 'ic_liq', 'ic_size', 'ic_mom']].round(3); o['vol_q_IS'] = np.searchsorted(np.sort(x.ic_vol.to_numpy()), o.ic_vol) / len(x); print(o.round(3).to_string(index=False))
