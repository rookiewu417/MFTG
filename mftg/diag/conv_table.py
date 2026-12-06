"""Style-free metrics under the two residual conventions, for the three current ensembles; noise lines under the new one.

Written 2026-12-07.  Until 2026-12-06 every style-free metric of this project (neutral IC, pure IC, right-tail hinge IC, ...) took the residual of the
score's UNIFORM rank on the style design.  From now on the score is rank-GAUSSED first (sig_eval.RESID = 'gauss', hinge_eval.GAUSS = True): the
uniform rank spaces all names equally and so flattens both tails; the residual of the raw z-score depends on the score's scale and skew
(mftg/diag/proj_form.py).  The head of the style-free score is close to volatility-neutral under both rank forms (tvr below: +0.06 / -0.04).  The label side is unchanged (RankIC against y10, e = residual of the uniform rank of y10).
Tables made before that date keep their numbers; this script gives the one comparison between the conventions:
  ensembles   NEU4, CAND, FACT (= CAND + _merge/mach/hR1_9)
  metrics     ic, head_ic (raw, same under both), nic5 (neutral IC, industry + 5 styles), nic (pure IC, industry + 14 styles), H_res, e10r, L_res, e1r,
              tvr (mean volatility z of the top 10% of the style-free score), top_vol (the same for the raw score)
  contrasts   CAND - NEU4, FACT - CAND, paired by week, 8 in-sample half-years, 4-week moving-block bootstrap; 2026H2X for the record
  noise       largest absolute pairwise in-sample difference among three seed sets in one place:
              slot = the dDMV slot of CAND (dDMV / _s2 / _s3);  add_R0 = CAND + hR0 (no-factor member added);  add_R1 = CAND + hR1 (factor member added)
Usage: pixi run python -W ignore mftg/diag/conv_table.py   -> runs/mftg/_sig_eval/conv/
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')     # one BLAS thread per pool worker: 9 workers x 12 threads made these scripts 30x slower
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
sys.argv, ARGV = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_eval as AE
HE, S = AE.HE, AE.S
OUT = S.RUNS / '_sig_eval' / 'conv'
M = '_merge/mach'; CAND, REST = AE.CAND, AE.REST
METRICS = ['ic', 'head_ic', 'nic5', 'nic', 'H_res', 'e10r', 'L_res', 'e1r', 'tvr', 'top_vol']
CONVS = ['rank', 'gauss']
SPECS = {'NEU4': [['mach/Daily-Neu'], ['mach/H256'], ['mach/C800'], ['mach/Full-Neu']], 'CAND': CAND, 'FACT': CAND + [[f'{M}/hR1_9']],
         'ref_a': [['mach/dDMV']] + REST, 'ref_b': [['mach/dDMV_s2']] + REST, 'ref_c': [['mach/dDMV_s3']] + REST,
         **{f'ADD_{a}|{t}': CAND + [[f'mach/{a}{s}']] for a in ('hR0', 'hR1') for t, s in (('a', ''), ('b', '_s2'), ('c', '_s3'))}}
NOISE = {'slot': ['ref_a', 'ref_b', 'ref_c'], 'add_R0': ['ADD_hR0|a', 'ADD_hR0|b', 'ADD_hR0|c'], 'add_R1': ['ADD_hR1|a', 'ADD_hR1|b', 'ADD_hR1|c']}


def eval_block(b, specs=None, convs=CONVS):
    """Every ensemble of specs on one block, under each convention; members are loaded once."""
    specs = SPECS if specs is None else specs; cache = {}; rows = []
    def get(m):
        if m not in cache: cache[m] = AE.load(m, b)
        return cache[m]
    for name, slots in specs.items():
        sl = []
        for rs in slots:
            ps = [get(m) for m in rs]
            if any(p is None for p in ps): sl = None; break
            sl.append(ps[0] if len(ps) == 1 else HE.zs(pd.concat(ps, axis=1).dropna().mean(1)))
        if sl is None: print('skip', name, b, flush=True); continue
        e = pd.concat(sl, axis=1).dropna().mean(1)
        for t in np.sort(e.index.get_level_values(0).unique())[::5]:
            g = e.loc[t]; j = g.index.to_numpy(); p = g.to_numpy(); u = S.univ[t, j]; j, p = j[u], p[u]
            y = S.Y10[t, j]; m = np.isfinite(y)
            if m.sum() < 100: continue
            j, p, y = j[m], p[m], y[m]; vol = np.asarray(S.STY[t, j, 1], dtype=float); vol = (vol - np.nanmean(vol)) / (np.nanstd(vol) + 1e-12)
            X14, X5 = HE.design(t, j), S.design(t, j); tv = float(np.nanmean(vol[np.argsort(p)[-(len(p) // 10):]]))
            for c in convs:
                HE.GAUSS = c == 'gauss'; zp = S.grank(p) if HE.GAUSS else S.zrank(p)
                rows.append({'var': name, 'conv': c, 'block': b, 't': int(t), **HE.hinge_scores(p, y, X14, vol), 'nic5': S.ric(S.resid(zp, X5), y), 'top_vol': tv})
    return pd.DataFrame(rows)


def contrasts(w, pairs, metrics=METRICS):
    """HE.contrast for a list of (a, b) on a weekly table of one convention."""
    old = HE.METRICS; HE.METRICS = metrics
    try: return pd.DataFrame([r for a, b in pairs for per in ('IS', 'OOS') for r in HE.contrast(w, a, b, per)])
    finally: HE.METRICS = old


def noise(w, names, metrics=METRICS):
    IS = w[w.block.isin(S.IS_BLOCKS)]; x = {n: IS[IS['var'] == n].set_index(['block', 't'])[metrics] for n in names}
    return {m: max(abs((x[a][m] - x[b][m]).mean()) for i, a in enumerate(names) for b in names[i + 1:]) for m in metrics}


def main():
    OUT.mkdir(parents=True, exist_ok=True); pd.set_option('display.width', 250)
    with Pool(9) as pool: w = pd.concat(pool.map(eval_block, S.IS_BLOCKS + [S.OOS]))
    w.to_csv(OUT / 'weekly.csv.gz', index=False); IS = w[w.block.isin(S.IS_BLOCKS)]; main3 = ['NEU4', 'CAND', 'FACT']
    print('== in-sample means'); print(IS[IS['var'].isin(main3)].groupby(['conv', 'var'])[METRICS].mean().round(4).to_string())
    print('\n== 2026H2X means (record only)'); print(w[(w.block == S.OOS) & w['var'].isin(main3)].groupby(['conv', 'var'])[METRICS].mean().round(4).to_string())
    allc = []
    for c in CONVS:
        cc = contrasts(w[w.conv == c], [('CAND', 'NEU4'), ('FACT', 'CAND')]); cc['conv'] = c; allc.append(cc); ci = cc[cc.period == 'IS']
        for title, col, nd in [('mean difference', 'mean', 4), ('t (mbb4)', 't_mbb4', 1), ('half-years positive', 'blocks_pos', 0)]:
            print(f'\n== {c}: in-sample {title}'); print(ci.pivot(index='pair', columns='metric', values=col)[METRICS].round(nd).to_string())
        print(f'\n== {c}: 2026H2X mean difference (record only)'); print(cc[cc.period == 'OOS'].pivot(index='pair', columns='metric', values='mean')[METRICS].round(4).to_string())
    pd.concat(allc).to_csv(OUT / 'contrasts.csv', index=False)
    nz = pd.DataFrame([{'conv': c, 'place': k, **noise(w[w.conv == c], v)} for c in CONVS for k, v in NOISE.items()]); nz.to_csv(OUT / 'noise.csv', index=False)
    print('\n== seed-only noise lines'); print(nz.round(5).to_string(index=False))


if __name__ == '__main__':
    main()
