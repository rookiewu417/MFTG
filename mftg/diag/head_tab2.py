
import numpy as np, pandas as pd
w = pd.read_csv('/home/ivenwu/projects/MFTG/runs/mftg/_sig_eval/mach_main/head_weekly.csv.gz')
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 60)
order = ['m_D', 'm_H6', 'm_C6', 'm_F', 'm_dDMV9', 'm_fVOL3', 'NEU4', 'CAND']
parts = ['2022H2', '2023H1', '2023H2', '2024H1', '2024H2', '2025H1', '2025H2', '2026H1', 'OOS-A', 'OOS-B']
for c in ('top_vol', 'top_liq', 'top_size', 'top_mom', 'top_beta', 'r2', 'top_raw'):
    p = w.pivot_table(index='ens', columns='part', values=c, aggfunc='mean').loc[order, parts]
    if c == 'top_raw': p = p * 25.2
    print('==', c); print(p.round(2).to_string())
