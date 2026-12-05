"""Label / input experiments on the risk-adjusted daily member (written 2026-12-05, before any of the new runs existed).

Two single changes to dDMV (--demean 1 --vol_label 20), each run once, nothing tuned afterwards (window 20, floor 0.005, median as they are):
  dDMVm  --vol_dm 1       label = (y10 - the day's median y10) / volatility: the market's move is taken out before the division
  dDMVs  --vol_scale 20   daily price inputs scaled to the day's median volatility, the stock's own volatility as an 11th input
each with the two seed sets of the reference (7,11,42 -> mach/dDMV;  101,202,303 -> mach/dDMV_s2), 9 blocks, normal two-stage training.

Compared: the candidate ensemble with only the dDMV slot changed,   slot + _merge/mach/H256_6 + _merge/mach/C800_6 + mach/fVOLf
  set 1: mach/<new> vs mach/dDMV      set 2: mach/<new>_s2 vs mach/dDMV_s2      pooled: both new runs vs dDMV + dDMV_s2 (6 seeds in the slot)
on weekly cross-sections as in sig_eval.py, paired by week, 8 in-sample half-years: neutral IC (primary), head IC, RankIC.
Noise: the same slot filled with dDMV / dDMV_s2 / dDMV_s3 (only the seeds differ) -> three pairwise differences at 3 seeds per slot;
NOISE[metric] = the largest absolute in-sample mean difference among them (a 6-seed slot is less noisy, so this is conservative for 'pooled').
Rule, fixed here:
  gain       pooled neutral-IC difference > NOISE[nic], positive in >= 6 of the 8 half-years, positive in each seed set taken separately,
             and the pooled head-IC and RankIC differences not below -NOISE of their own
  trade-off  the neutral-IC conditions hold but head IC or RankIC falls by more than its noise -> reported as such, not adopted
  no gain    anything else
For the record only: the member alone, its increment over the reference ensemble (residual on industry + styles + the reference score),
top-decile volatility exposure, and 2026H2X (looked at before).  The input run changes the width of the first layer, so equal seeds do not
give equal initial weights; its per-set pairing is weaker than the label run's and it is judged by the same noise threshold.

Usage: pixi run python -W ignore mftg/diag/slot_eval.py            -> runs/mftg/_sig_eval/slot_noise/   (seed noise only; needs no new run)
       pixi run python -W ignore mftg/diag/slot_eval.py dDMVm      -> runs/mftg/_sig_eval/slot_dDMVm/
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sig_eval as S

REST = ['_merge/mach/H256_6', '_merge/mach/C800_6', 'mach/fVOLf']
NEW = sys.argv[1] if len(sys.argv) > 1 else ''
OUT = S.RUNS / '_sig_eval' / (f'slot_{NEW}' if NEW else 'slot_noise')
SLOTS = {'ref_a': ['mach/dDMV'], 'ref_b': ['mach/dDMV_s2'], 'ref_c': ['mach/dDMV_s3'], 'ref_ab': ['mach/dDMV', 'mach/dDMV_s2']}
NULL = [('ref_b', 'ref_a'), ('ref_c', 'ref_a'), ('ref_c', 'ref_b')]
PAIRS = []
if NEW:
    SLOTS.update({'new_a': [f'mach/{NEW}'], 'new_b': [f'mach/{NEW}_s2'], 'new_ab': [f'mach/{NEW}', f'mach/{NEW}_s2']})
    PAIRS = [('new_a', 'ref_a'), ('new_b', 'ref_b'), ('new_ab', 'ref_ab')]
METRICS = ['nic', 'head_ic', 'ic']


def zs(s): return s.groupby(level=0).transform(lambda v: (v - v.mean()) / (v.std() + 1e-12))


def slot(runs, b):
    ps = [S.member(m, b) for m in runs]
    return None if any(p is None for p in ps) else zs(pd.concat(ps, axis=1).dropna().mean(1))


def score(p, y, X, vol):
    n = len(p); zp = S.zrank(p); o = np.argsort(p); top = o[-int(n * 0.3):]
    return {'ic': S.ric(p, y), 'nic': S.ric(S.resid(zp, X), y), 'head_ic': S.ric(p[top], y[top]), 'top_vol': float(np.nanmean(vol[o[-(n // 10):]]))}


def main():
    OUT.mkdir(parents=True, exist_ok=True); rows = []
    for b in S.IS_BLOCKS + [S.OOS]:
        rest = [S.member(m, b) for m in REST]; sl = {k: slot(v, b) for k, v in SLOTS.items()}
        if any(r is None for r in rest) or any(v is None for v in sl.values()): print('skip', b); continue
        d = pd.concat({**{f'e_{k}': pd.concat([v] + rest, axis=1).dropna().mean(1) for k, v in sl.items()}, **{f'm_{k}': v for k, v in sl.items()}}, axis=1).dropna()
        for t in np.sort(d.index.get_level_values(0).unique())[::5]:
            g = d.loc[t]; j = g.index.to_numpy(); u = S.univ[t, j]; g, j = g[u], j[u]
            y = S.Y10[t, j]; m = np.isfinite(y)
            if m.sum() < 100: continue
            g, j, y = g[m], j[m], y[m]; X = S.design(t, j)
            vol = np.asarray(S.STY[t, j, 1], dtype=float); vol = (vol - np.nanmean(vol)) / (np.nanstd(vol) + 1e-12)
            for c in g.columns:
                r = {'block': b, 't': t, 'var': c, **score(g[c].to_numpy(), y, X, vol)}
                if c.startswith('m_new'):       # what the new member adds to the reference ensemble with the same seed set
                    ref = g['e_ref' + c[5:]].to_numpy(); r['incr_ic'] = S.ric(S.resid(S.zrank(g[c].to_numpy()), np.column_stack([X, S.zrank(ref)])), y)
                    r['corr_ref_member'] = S.ric(g[c].to_numpy(), g['m_ref' + c[5:]].to_numpy())
                rows.append(r)
    w = pd.DataFrame(rows); w.to_csv(OUT / 'weekly.csv.gz', index=False); pd.set_option('display.width', 250)
    IS = w[w.block.isin(S.IS_BLOCKS)]; cols = [c for c in ['ic', 'nic', 'head_ic', 'top_vol', 'incr_ic', 'corr_ref_member'] if c in w]
    print('== in-sample means (e_ = ensemble with that slot, m_ = the slot member alone)'); print(IS.groupby('var')[cols].mean().round(4).to_string())
    print('\n== 2026H2X means (record only)'); print(w[w.block == S.OOS].groupby('var')[cols].mean().round(4).to_string())

    def contrast(a, r, per):
        sel = w.block.isin(S.IS_BLOCKS) if per == 'IS' else w.block == S.OOS
        x = w[sel & (w['var'] == f'e_{a}')].set_index(['block', 't'])[METRICS]; y = w[sel & (w['var'] == f'e_{r}')].set_index(['block', 't'])[METRICS]
        dl = (x - y).dropna(); bd = dl.groupby('block').mean()
        return [{'pair': f'{a}-{r}', 'period': per, 'metric': k, 'mean': dl[k].mean(), 't_week': dl[k].mean() / dl[k].std() * np.sqrt(len(dl)),
                 'blocks_pos': int((bd[k] > 0).sum()), 'blocks': len(bd), 'weeks': len(dl)} for k in METRICS] if len(dl) else []

    nul = pd.DataFrame([r for a, b in NULL for per in ('IS', 'OOS') for r in contrast(a, b, per)])
    noise = nul[nul.period == 'IS'].groupby('metric')['mean'].apply(lambda v: v.abs().max())
    print('\n== seed-only differences in the slot (3 seeds each)'); print(nul.round(4).to_string(index=False))
    print('\nNOISE (largest absolute in-sample mean difference):', noise.round(4).to_dict())
    nul.to_csv(OUT / 'noise.csv', index=False)
    if not NEW: return
    c = pd.DataFrame([r for a, b in PAIRS for per in ('IS', 'OOS') for r in contrast(a, b, per)]); c.to_csv(OUT / 'contrasts.csv', index=False)
    print(f'\n== {NEW} in the slot vs dDMV with the same seeds (ensemble level, paired by week)'); print(c.round(4).to_string(index=False))
    g = c[c.period == 'IS'].set_index(['pair', 'metric']); pool = g.loc['new_ab-ref_ab']
    nic_ok = (pool.loc['nic', 'mean'] > noise['nic'] and pool.loc['nic', 'blocks_pos'] >= 6
              and g.loc[('new_a-ref_a', 'nic'), 'mean'] > 0 and g.loc[('new_b-ref_b', 'nic'), 'mean'] > 0)
    side_ok = all(pool.loc[k, 'mean'] >= -noise[k] for k in ('head_ic', 'ic'))
    print('\nverdict by the rule in the docstring:', 'gain' if nic_ok and side_ok else 'trade-off' if nic_ok else 'no gain')


if __name__ == '__main__':
    main()
