"""Factor-version arms on the mach pack, judged on the long side of the style-free signal.  Rule written 2026-12-05 before any of these runs existed.

Arms (daily members, dDMV configuration, trained from 2020-04; seeds 7,11,42; suffix _s2 / _s3 = seed sets 101,202,303 / 505,606,707):
  hR0  old objective, no factors (control)          hR1  old objective + factor branch (the old pipeline's hF278 on the new 281-factor pack)
  hN0  new objective, no factors                    hN1  new objective + factor branch          hN2  new objective + rank-8 bilinear factor term
  new objective = label residual on industry + 14 styles (--neutral 3), prediction projected off the same design inside the loss and in the saved
  file (--proj 1), loss 0.3 * corr + 0.7 * corr(softplus(4 * (zscore - 0.5)), label) (--hinge 0.7), early stop on the validation hinge IC.
  The constants were fixed before the runs and are not tuned afterwards.
  hR0@p, hR1@p = old-objective predictions projected off industry + 14 styles after the fact (zero-cost control: is the new objective more than neutralisation?)
Ensembles: ADD_x = CAND + x (five equal votes), CAND = _merge/mach/dDMV9 + _merge/mach/H256_6 + _merge/mach/C800_6 + mach/fVOLf  (main form);
           REP_x = x in the dDMV slot (x + H256_6 + C800_6 + fVOLf), against REP_ref = mach/dDMV with the same seeds in the slot.
Metrics per weekly cross-section (mftg/diag/hinge_eval.py with the 14-style design):
  co-primary  H_res, e10r      right tail of the style-free score: hinge IC, mean residual y10 of its top 10% (bp per 10 days)
  location    L_res, e1r       the same on the left tail (where does a gain sit?);  nic = pure IC (industry + 14 styles)
  guardrails  H_raw, e10, top_vol   on the raw score: hinge IC, residual return of the raw top 10%, mean volatility z of the raw top 10%
  record      ic, head_ic      (a style-free added member lowers both by construction; they do not bind)
Contrasts, paired by week over the 8 in-sample half-years, s.e. by a 4-week moving-block bootstrap:
  vs CAND     ADD_x - CAND,  REP_x - REP_ref                   every arm
  factors     hR1 - hR0,  hN1 - hN0,  hN2 - hN0                both forms
  objective   hN1 - hR1@p,  hN0 - hR0@p,  hN1 - hR1            both forms
  wiring      hN2 - hN1
Rule
  after the first seed set (it can only stop arms): an arm goes on to the other two seed sets when ADD_x - CAND is positive on H_res and on e10r;
      hR0 always goes on (it gives the noise of the add form).
  with three seed sets: NOISE[m] = largest absolute pairwise in-sample mean difference among ADD_hR0, ADD_hR0_s2, ADD_hR0_s3 (seed-only differences of an added member).
      'gain'       pooled (the three seed sets as one vote) ADD_x - CAND: H_res > NOISE and e10r > NOISE, each positive in >= 6 of 8 half-years and in every
                   seed set taken alone; and H_raw, e10 not below -NOISE of their own, top_vol not above +NOISE
      'trade-off'  the primary conditions hold, a guardrail fails -> reported, not adopted
      'no gain'    otherwise
      The factors count as the source only if ADD_x - ADD_(the no-factor arm of the same objective) also exceeds NOISE on H_res and e10r.
      The new objective counts as more than neutralisation only if ADD_hN1 (or hN2) - ADD_hR1@p exceeds NOISE on H_res and e10r;
      if hR1 passes and neither does, the simpler old design is the factor version.
  2026H2X is printed for the record only (18 weekly cross-sections, seen many times for the other members).
Added 2026-12-06, after a dry run of this script on the first 5 blocks (not part of the rule, for interpretation only): the metrics rank the score before
  taking the residual, so a member whose style part was removed BEFORE the ensemble is formed gets more weight in the style-free ensemble than the other
  four votes - the projected controls gained about as much as the new-objective arms.  The form in which every vote is treated alike:
    P_CAND = the four CAND members, each projected off industry + 14 styles before averaging;   PADD_x = P_CAND + x projected the same way
  and the contrasts PADD_x - P_CAND, PADD_hR1 - PADD_hR0, PADD_hN1 - PADD_hN0, PADD_hN2 - PADD_hN0, PADD_hN1 - PADD_hR1, PADD_hN2 - PADD_hN1.
Usage: pixi run python -W ignore mftg/diag/arm_eval.py              first seed set          -> runs/mftg/_sig_eval/arms_a/
       pixi run python -W ignore mftg/diag/arm_eval.py a _s2 _s3    the three sets + pooled -> runs/mftg/_sig_eval/arms_abc/   ('a' = no suffix)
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
import hinge_eval as HE
S = HE.S
HE.STY14 = True; HE.X14 = np.load(S.OUT / 'mftg' / 'sty14.npy', mmap_mode='r')
HE.METRICS = METRICS = ['H_res', 'e10r', 'L_res', 'e1r', 'nic', 'H_raw', 'e10', 'top_vol', 'ic', 'head_ic']
SUF = ['' if a == 'a' else a for a in ARGV] or ['']
OUT = S.RUNS / '_sig_eval' / ('arms_' + ''.join('a' if s == '' else s.strip('_s') for s in SUF).replace('23', 'bc').replace('2', 'b').replace('3', 'c'))
M = '_merge/mach'; REST = [[f'{M}/H256_6'], [f'{M}/C800_6'], ['mach/fVOLf']]; CAND = [[f'{M}/dDMV9']] + REST
PCAND = [[rs[0] + '@p'] for rs in CAND]
ARMS = ['hR0', 'hR1', 'hN0', 'hN1', 'hN2', 'hR0@p', 'hR1@p']
NOFAC = {'hR1': 'hR0', 'hN1': 'hN0', 'hN2': 'hN0'}


def runs(arm, s): return f'mach/{arm[:-2]}{s}@p' if arm.endswith('@p') else f'mach/{arm}{s}'
def have(arm, s): return (S.RUNS / runs(arm, s).replace('@p', '') / '2026H1_pred.npz').exists()


def load(m, b):
    if not m.endswith('@p'): return S.member(m, b)
    s = S.member(m[:-2], b)
    if s is None: return None
    out = []
    for t, g in s.groupby(level=0):
        j = g.index.get_level_values(1).to_numpy(); X = HE.design(t, j); p = g.to_numpy()
        out.append(pd.Series(p - X @ np.linalg.lstsq(X, p, rcond=None)[0], index=g.index))
    return HE.zs(pd.concat(out))


SPECS = {}      # filled in main() before the pool forks


def eval_block(b):
    """All ensembles of SPECS on one block; every member (plain or projected) is loaded once."""
    cache = {}; rows = []
    def get(m):
        if m not in cache: cache[m] = load(m, b)
        return cache[m]
    for name, slots in SPECS.items():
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
            rows.append({'var': name, 'block': b, 't': int(t), **HE.hinge_scores(p, y, HE.design(t, j)), 'top_vol': float(np.nanmean(vol[np.argsort(p)[-(len(p) // 10):]]))})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True); pd.set_option('display.width', 260); pd.set_option('display.max_rows', 500)
    specs = {'CAND': CAND, 'P_CAND': PCAND}; sets = {}
    for s in SUF:
        tag = 'a' if s == '' else s[1:]; sets[tag] = s
        specs[f'REP_ref|{tag}'] = [[f'mach/dDMV{s}']] + REST
        for arm in ARMS:
            if have(arm, s): specs[f'ADD_{arm}|{tag}'] = CAND + [[runs(arm, s)]]; specs[f'REP_{arm}|{tag}'] = [[runs(arm, s)]] + REST; specs[f'm_{arm}|{tag}'] = [[runs(arm, s)]]
            if have(arm, s) and not arm.endswith('@p'): specs[f'PADD_{arm}|{tag}'] = PCAND + [[f'mach/{arm}{s}@p']]
    if len(SUF) > 1:
        specs['REP_ref|pool'] = [[f'mach/dDMV{s}' for s in SUF]] + REST
        for arm in ARMS:
            if all(have(arm, s) for s in SUF):
                specs[f'ADD_{arm}|pool'] = CAND + [[runs(arm, s) for s in SUF]]; specs[f'REP_{arm}|pool'] = [[runs(arm, s) for s in SUF]] + REST
                if not arm.endswith('@p'): specs[f'PADD_{arm}|pool'] = PCAND + [[f'mach/{arm}{s}@p' for s in SUF]]
    SPECS.update(specs)
    with Pool(9) as pool: w = pd.concat(pool.map(eval_block, S.IS_BLOCKS + [S.OOS]))
    w.to_csv(OUT / 'weekly.csv.gz', index=False); got = set(w['var'])
    IS = w[w.block.isin(S.IS_BLOCKS)]
    print('== in-sample means'); print(IS.groupby('var')[METRICS].mean().round(4).to_string())
    print('\n== 2026H2X means (record only)'); print(w[w.block == S.OOS].groupby('var')[METRICS].mean().round(4).to_string())
    pairs = []
    for tag in list(sets) + (['pool'] if len(SUF) > 1 else []):
        for arm in ARMS:
            pairs += [(f'ADD_{arm}|{tag}', 'CAND'), (f'REP_{arm}|{tag}', f'REP_ref|{tag}'), (f'PADD_{arm}|{tag}', 'P_CAND')]
        for f in ('ADD', 'REP'):
            pairs += [(f'{f}_{x}|{tag}', f'{f}_{r}|{tag}') for x, r in [('hR1', 'hR0'), ('hN1', 'hN0'), ('hN2', 'hN0'), ('hN1', 'hR1@p'), ('hN2', 'hR1@p'), ('hN0', 'hR0@p'), ('hN1', 'hR1'), ('hN2', 'hN1')]]
        pairs += [(f'PADD_{x}|{tag}', f'PADD_{r}|{tag}') for x, r in [('hR1', 'hR0'), ('hN1', 'hN0'), ('hN2', 'hN0'), ('hN1', 'hR1'), ('hN2', 'hN1')]]
    pairs = [('P_CAND', 'CAND')] + [(a, r) for a, r in pairs if a in got and r in got]
    c = pd.DataFrame([r for a, b in pairs for per in ('IS', 'OOS') for r in HE.contrast(w, a, b, per)]); c.to_csv(OUT / 'contrasts.csv', index=False)
    ci = c[c.period == 'IS']
    for title, col, nd in [('mean difference', 'mean', 4), ('t (mbb4)', 't_mbb4', 1), ('half-years with a positive difference', 'blocks_pos', 0)]:
        print(f'\n== in-sample contrasts: {title}'); print(ci.pivot(index='pair', columns='metric', values=col)[METRICS].loc[[f'{a}-{r}' for a, r in pairs]].round(nd).to_string())
    print('\n== 2026H2X contrasts: mean difference (record only)'); co = c[c.period == 'OOS']
    if len(co): print(co.pivot(index='pair', columns='metric', values='mean')[METRICS].round(4).to_string())
    g = ci.set_index(['pair', 'metric'])
    def d(a, r, m, col='mean'): return g.loc[(f'{a}-{r}', m), col] if (f'{a}-{r}', m) in g.index else np.nan
    print('\n== rule')
    if len(SUF) == 1:
        tag = list(sets)[0]
        for arm in ARMS:
            if f'ADD_{arm}|{tag}' in got:
                h, e = d(f'ADD_{arm}|{tag}', 'CAND', 'H_res'), d(f'ADD_{arm}|{tag}', 'CAND', 'e10r')
                print(f'{arm:6s} ADD - CAND: H_res {h:+.4f}  e10r {e:+.2f} bp  ->', 'goes on' if (h > 0 and e > 0) or arm == 'hR0' else 'stops', '(control)' if arm.endswith('@p') or arm == 'hR0' else '')
        return
    tags = list(sets); noise = {}
    if all(f'ADD_hR0|{t}' in got for t in tags):
        x = {t: IS[IS['var'] == f'ADD_hR0|{t}'].set_index(['block', 't'])[METRICS] for t in tags}
        noise = {m: max(abs((x[a][m] - x[b][m]).mean()) for i, a in enumerate(tags) for b in tags[i + 1:]) for m in METRICS}
        print('NOISE (add form, seed-only):', {k: round(v, 5) for k, v in noise.items()})
    for arm in ARMS:
        a = f'ADD_{arm}|pool'
        if a not in got or not noise: continue
        prim = all(d(a, 'CAND', m) > noise[m] and d(a, 'CAND', m, 'blocks_pos') >= 6 and all(d(f'ADD_{arm}|{t}', 'CAND', m) > 0 for t in tags) for m in ('H_res', 'e10r'))
        guard = d(a, 'CAND', 'H_raw') >= -noise['H_raw'] and d(a, 'CAND', 'e10') >= -noise['e10'] and d(a, 'CAND', 'top_vol') <= noise['top_vol']
        extra = ''
        if arm in NOFAC and f'ADD_{NOFAC[arm]}|pool' in got:
            extra += f" | factors are the source: {all(d(a, f'ADD_{NOFAC[arm]}|pool', m) > noise[m] for m in ('H_res', 'e10r'))}"
        if arm in ('hN1', 'hN2') and 'ADD_hR1@p|pool' in got:
            extra += f" | more than neutralisation: {all(d(a, 'ADD_hR1@p|pool', m) > noise[m] for m in ('H_res', 'e10r'))}"
        print(f'{arm:6s}', 'gain' if prim and guard else 'trade-off' if prim else 'no gain', extra)


if __name__ == '__main__':
    main()
