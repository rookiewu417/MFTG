"""The one tick-factor arm of the factor version.  Rule written 2026-12-07, before the runs existed.

Arm     hT1 = hR1 (dDMV configuration from 2020-04 + factor MLP branch) with the factor set extended from 281 to 306: the 25 tick factors of
        build/mach/hybrid/tick_main.txt (hybrid/build_pack.py --stage tick, selected without the label) appended to the main set.
        Seed sets as hR1: 7,11,42 / 101,202,303 / 505,606,707 -> mach/hT1, hT1_s2, hT1_s3; 9 blocks.
Compared (announced as 'the form in which every vote is treated alike'; changed before the runs to the form the factor version actually uses, which is
        fair here because neither member is projected beforehand; the all-projected form is printed for the record):
        TICK = CAND + hT1   against   FACT = CAND + hR1,   same seed set (a, b, c) and the three sets pooled into one vote (9 seeds each).
Metrics as in conv_table.py with the rank-gauss convention (hinge_eval.GAUSS); the old convention is printed for the record.
Noise   NOISE[m] = largest absolute pairwise in-sample difference among CAND + hR1, CAND + hR1_s2, CAND + hR1_s3 (seed-only differences of the
        added factor member), measured under the same convention.
Rule    'gain'       pooled TICK - FACT: pure IC (nic) > NOISE and right-tail hinge IC (H_res) > NOISE, each positive in >= 6 of the 8 in-sample half-years
                     and in each of the three same-seed pairs; and raw IC, raw head IC not below -NOISE of their own, top_vol not above +NOISE
        'trade-off'  the primary conditions hold, a guardrail fails -> reported, not adopted
        'no gain'    otherwise
Consequences, fixed beforehand:
        no gain / trade-off -> the factor version stays CAND + hR1_9, and no further model work is done on the factor line.
        gain -> NOT adopted yet.  The tick factors are old values spliced with re-written ones from 2026-07-31 on, i.e. inside 2026H2X, so this
                member's 2026H2X numbers are not evidence either way; adoption waits for a check of the new values against the old definition on
                live days for the 25 factors and for forward weeks.
2026H2X is printed for the record only.
Usage: pixi run python -W ignore mftg/diag/tick_eval.py   -> runs/mftg/_sig_eval/tick/
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')     # one BLAS thread per pool worker: 9 workers x 12 threads made these scripts 30x slower
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import conv_table as CT
AE, HE, S = CT.AE, CT.HE, CT.S
OUT = S.RUNS / '_sig_eval' / 'tick'
SETS = [('a', ''), ('b', '_s2'), ('c', '_s3')]; CAND, PCAND = AE.CAND, AE.PCAND
SPECS = {'CAND': CAND}
for t, s in SETS:
    SPECS[f'FACT|{t}'] = CAND + [[f'mach/hR1{s}']]; SPECS[f'TICK|{t}'] = CAND + [[f'mach/hT1{s}']]
    SPECS[f'PFACT|{t}'] = PCAND + [[f'mach/hR1{s}@p']]; SPECS[f'PTICK|{t}'] = PCAND + [[f'mach/hT1{s}@p']]
SPECS['FACT|pool'] = CAND + [[f'mach/hR1{s}' for _, s in SETS]]; SPECS['TICK|pool'] = CAND + [[f'mach/hT1{s}' for _, s in SETS]]
SPECS['PFACT|pool'] = PCAND + [[f'mach/hR1{s}@p' for _, s in SETS]]; SPECS['PTICK|pool'] = PCAND + [[f'mach/hT1{s}@p' for _, s in SETS]]
SPECS['m_hR1_9'] = [[f'mach/hR1{s}' for _, s in SETS]]; SPECS['m_hT1_9'] = [[f'mach/hT1{s}' for _, s in SETS]]
M = CT.METRICS


def block(b): return CT.eval_block(b, SPECS)


def main():
    OUT.mkdir(parents=True, exist_ok=True); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
    with Pool(9) as pool: w = pd.concat(pool.map(block, S.IS_BLOCKS + [S.OOS]))
    w.to_csv(OUT / 'weekly.csv.gz', index=False)
    tags = [t for t, _ in SETS] + ['pool']; pairs = [(f'TICK|{t}', f'FACT|{t}') for t in tags] + [(f'PTICK|{t}', f'PFACT|{t}') for t in tags] + [('TICK|pool', 'CAND'), ('FACT|pool', 'CAND'), ('m_hT1_9', 'm_hR1_9')]
    for c in ['gauss', 'rank']:
        wc = w[w.conv == c]; IS = wc[wc.block.isin(S.IS_BLOCKS)]
        print(f'\n######## convention: {c}' + ('  (the rule uses this one)' if c == 'gauss' else '  (record only)'))
        print('== in-sample means'); print(IS[IS['var'].isin(['CAND', 'FACT|pool', 'TICK|pool', 'PFACT|pool', 'PTICK|pool', 'm_hR1_9', 'm_hT1_9'])].groupby('var')[M].mean().round(4).to_string())
        cc = CT.contrasts(wc, pairs); cc.to_csv(OUT / f'contrasts_{c}.csv', index=False); ci = cc[cc.period == 'IS']; order = [f'{a}-{r}' for a, r in pairs]
        for title, col, nd in [('mean difference', 'mean', 4), ('t (mbb4)', 't_mbb4', 1), ('half-years positive', 'blocks_pos', 0)]:
            print(f'\n== in-sample {title}'); print(ci.pivot(index='pair', columns='metric', values=col)[M].loc[order].round(nd).to_string())
        print('\n== 2026H2X mean difference (record only; the tick factors are spliced inside this window)'); print(cc[cc.period == 'OOS'].pivot(index='pair', columns='metric', values='mean')[M].loc[order].round(4).to_string())
        nz = CT.noise(wc, [f'FACT|{t}' for t, _ in SETS]); print('\nNOISE (CAND + hR1, seed-only):', {k: round(v, 5) for k, v in nz.items()})
        if c != 'gauss': continue
        g = ci.set_index(['pair', 'metric'])
        def d(t, m, col='mean'): return g.loc[(f'TICK|{t}-FACT|{t}', m), col]
        prim = all(d('pool', m) > nz[m] and d('pool', m, 'blocks_pos') >= 6 and all(d(t, m) > 0 for t, _ in SETS) for m in ('nic', 'H_res'))
        guard = d('pool', 'ic') >= -nz['ic'] and d('pool', 'head_ic') >= -nz['head_ic'] and d('pool', 'top_vol') <= nz['top_vol']
        print('\n== rule:', 'gain' if prim and guard else 'trade-off' if prim else 'no gain',
              '| pooled nic %+.4f (noise %.4f)  H_res %+.4f (noise %.4f)' % (d('pool', 'nic'), nz['nic'], d('pool', 'H_res'), nz['H_res']),
              '| per seed set nic', [round(d(t, 'nic'), 4) for t, _ in SETS], 'H_res', [round(d(t, 'H_res'), 4) for t, _ in SETS])


if __name__ == '__main__':
    main()
