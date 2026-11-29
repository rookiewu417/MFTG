"""In-sample staleness test (2026-11-29): every block predicted with the checkpoints of one and two blocks earlier
(runs/mftg/_xfit/<run>_lag1|2, made with train_mftg.py --load_model on CPU). Compares, on the blocks all variants have,
the fresh fit, the stale fits and per-date z-score averages of vintages, for the daily members and for the two ensembles
(the intraday member is always the fresh one: its checkpoints need a GPU to replay).
usage: pixi run python -W ignore mftg/diag/stale_eval.py"""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.argv = ['x']
import head_diag as H
S = H.S; R = Path('/home/ivenwu/projects/MFTG'); RUNS = R / 'runs/mftg'
SETS = {'D': ['Daily-Neu'], 'H': ['H256'], 'C': ['C800'], 'dDMV9': ['dDMV', 'dDMV_s2', 'dDMV_s3'], 'H6': ['H256', 'H256_s2'], 'C6': ['C800', 'C800_s2']}
def merge(name, runs):
    if not (RUNS / '_merge' / name).exists(): subprocess.run([sys.executable, str(R / 'mftg/merge_runs.py'), name, *runs], check=True, capture_output=True)
    return '_merge/' + name
V = {}                                   # V[member][variant] = run path
for m, runs in SETS.items():
    V[m] = {'fresh': merge(f'xfit/{m}_fresh', [f'mach/{r}' for r in runs]), 'lag1': merge(f'xfit/{m}_lag1', [f'_xfit/{r}_lag1' for r in runs]), 'lag2': merge(f'xfit/{m}_lag2', [f'_xfit/{r}_lag2' for r in runs])}
    V[m]['avg01'] = merge(f'xfit/{m}_avg01', [V[m]['fresh'], V[m]['lag1']]); V[m]['avg012'] = merge(f'xfit/{m}_avg012', [V[m]['fresh'], V[m]['lag1'], V[m]['lag2']])
    V[m]['avg12'] = merge(f'xfit/{m}_avg12', [V[m]['lag1'], V[m]['lag2']])
VAR = ['fresh', 'lag1', 'lag2', 'avg01', 'avg012', 'avg12']
specs = {}
for v in VAR:
    for m in SETS: specs[f'{m}|{v}'] = [V[m][v]]
    specs[f'NEU4|{v}'] = [V['D'][v], V['H'][v], V['C'][v], 'mach/Full-Neu']
    specs[f'CAND|{v}'] = [V['dDMV9'][v], V['H6'][v], V['C6'][v], 'mach/fVOLf']
if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(6) as pool: w = pd.concat(pool.map(H.run, list(specs.items())), ignore_index=True)
    w[['member', 'variant']] = w.ens.str.split('|', expand=True); w['per'] = np.where(w.block != '2026H2X', 'IS', np.where(w.date <= 20260910, 'OOS-A', 'OOS-B'))
    w.to_csv(RUNS / '_sig_eval/mach_main/stale_weekly.csv.gz', index=False)
    pd.set_option('display.width', 250); A = 25.2
    common = ['2023H2', '2024H1', '2024H2', '2025H1', '2025H2', '2026H1']      # blocks every variant has (lag2 starts at 2023H2)
    x = w[w.block.isin(common)]
    print('== in-sample, 6 common half-years (', x[x.ens == 'NEU4|fresh'].shape[0], 'weekly cross-sections ): mean by variant')
    for met in ('ic', 'nic', 'head_raw', 'top_raw', 'top_vol'):
        p = x.pivot_table(index='member', columns='variant', values=met, aggfunc='mean')[VAR].loc[['NEU4', 'CAND', 'D', 'H', 'C', 'dDMV9', 'H6', 'C6']]
        print('--', met, '(annualised)' if met == 'top_raw' else ''); print((p * (A if met == 'top_raw' else 1)).round(4 if met != 'top_raw' else 3).to_string())
    print('== paired differences vs fresh on the weekly rows (mean, t; t is overstated ~1.4x by the overlapping 10-day label), ensembles')
    for e in ('NEU4', 'CAND'):
        f = x[x.ens == f'{e}|fresh'].set_index('t')
        for v in VAR[1:]:
            g = x[x.ens == f'{e}|{v}'].set_index('t'); out = []
            for met in ('ic', 'nic', 'head_raw', 'top_raw'):
                d = (g[met] - f[met]).dropna(); out.append(f'{met} {d.mean():+.4f} (t {d.mean() / (d.std(ddof=1) / np.sqrt(len(d))):+.1f})')
            print(f'  {e} {v:7s}', ' | '.join(out))
    print('== per half-year: ensembles, IC / neutral IC / head IC / top-decile vol exposure')
    for e in ('NEU4', 'CAND'):
        for met in ('ic', 'nic', 'head_raw', 'top_vol'):
            p = w[w.member == e].assign(part=lambda d: np.where(d.per == 'IS', d.block, d.per)).pivot_table(index='part', columns='variant', values=met, aggfunc='mean')[VAR]; print(e, met); print(p.round(3).to_string())
    print('== half-years won vs fresh (IC / neutral IC / head IC), common in-sample blocks')
    for e in ('NEU4', 'CAND'):
        b = x[x.member == e].groupby(['variant', 'block'])[['ic', 'nic', 'head_raw']].mean()
        for v in VAR[1:]: print(f'  {e} {v:7s}', {m: int((b.loc[v][m] > b.loc['fresh'][m]).sum()) for m in ('ic', 'nic', 'head_raw')}, 'of', len(common))
    print('== lag1 on its 7 blocks (2023H1..2026H1) vs fresh')
    y = w[w.block.isin(['2023H1'] + common) & w.variant.isin(['fresh', 'lag1', 'avg01'])]
    print(y.pivot_table(index='member', columns='variant', values=['ic', 'nic', 'head_raw'], aggfunc='mean').round(4).loc[['NEU4', 'CAND', 'D', 'H', 'C', 'dDMV9']].to_string())
