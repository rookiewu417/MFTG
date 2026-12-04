"""Refit-trajectory experiment on the plain daily member (written 2026-12-04, before any result existed).

Question: is the head of the plain daily members hurt by long refits (TRACKS "样本外多头端诊断", point 4), when the only thing that
changes is how long the same refit runs?  Run: train_mftg.py --traj (refit stage only, per seed the number of epochs the normal
run used = max(1, round(1.1 x best_epoch)) from runs/mftg/mach/Daily-Neu logs, explicit seed, constant learning rate), test
predictions saved at half of the gradient steps and after every epoch -> runs/mftg/mach/Daily-Neu_tj/<block>_traj_pred.npz.

Contrasts fixed in advance (member = mean of the 3 seeds' per-date z-scores; 8 in-sample half-years; 2026H2X is shown for the record
only, it has been looked at before):
  HALF  vs FULL        every seed stopped at half of its gradient steps vs its full length
  HALF_long  vs FULL   only the seeds with >= 7 refit epochs are halved
  HALF_short vs FULL   only the seeds with <  7 refit epochs are halved
  CAP6  vs FULL        every seed stopped after min(E, 6) epochs (the cap TRACKS left for the next routine retrain)
Judged on head IC (inside the member's top 30%) and neutral IC together, weekly cross-sections as in sig_eval.py, paired by week and
by half-year.  A shorter refit is supported when head IC is higher in at least 6 of the 8 half-years and neutral IC is not more than
0.002 lower.  The per-epoch curve (EP1..EP12: every seed at min(E, k) epochs) and the top-decile volatility exposure are descriptive.
The same contrasts, unchanged, apply to the other daily members run the same way (added 2026-12-04 before their results existed:
dDMV_tj vs mach/dDMV, H256_tj vs mach/H256, C800_tj vs mach/C800; pass run and ref on the command line).
Second run (added 2026-12-04 after the Daily-Neu_tj and dDMV_tj results, before its own results existed): Daily-Neu_t12 and dDMV_t12,
every seed trained for 12 epochs (--traj 12,12,12), so EPk is the member with every seed at exactly k epochs.  ES = the same
trajectories read at each seed's early-stopped length min(E, 12), E from the normal run's log.  Fixed contrasts, same judging rule:
  Daily-Neu_t12:  EP6 vs ES (a fixed 6 epochs for every seed, also lengthening the short ones);  AVG4_6 vs EP6 (mean of the epoch 4-6 predictions)
  dDMV_t12:       EP12 vs ES (does the member gain from training past its early stop);            AVG10_12 vs EP12
The curve EP1..EP12 is descriptive; picking another k from it would be an in-sample choice and is not a result.
Check of the run itself: FULL against the normal run's member (REF, runs/mftg/mach/Daily-Neu) - same length, another initialisation.

Usage: pixi run python -W ignore mftg/diag/traj_eval.py [run] [ref]      -> runs/mftg/_sig_eval/traj/
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sig_eval as S

RUN = sys.argv[1] if len(sys.argv) > 1 else 'mach/Daily-Neu_tj'
REF = sys.argv[2] if len(sys.argv) > 2 else 'mach/Daily-Neu'
OUT = S.RUNS / '_sig_eval' / ('traj' if RUN == 'mach/Daily-Neu_tj' else 'traj_' + RUN.split('/')[-1])
CURVE = list(range(1, 13))
MAIN = ['FULL', 'HALF', 'HALF_long', 'HALF_short', 'CAP6']
PAIRS = [('HALF', 'FULL'), ('HALF_long', 'FULL'), ('HALF_short', 'FULL'), ('CAP6', 'FULL'), ('FULL', 'REF')]
if RUN.endswith('_t12'):
    MAIN = ['ES', 'EP6', 'EP12', 'AVG4_6', 'AVG10_12']
    PAIRS = [('EP6', 'ES'), ('AVG4_6', 'EP6'), ('EP12', 'ES'), ('AVG10_12', 'EP12'), ('ES', 'REF')]
METRICS = ['ic', 'nic', 'head_ic', 'top_vol']


def variants(b):
    f = S.RUNS / RUN / f'{b}_traj_pred.npz'
    if not f.exists(): return None
    z = np.load(f); lg = json.loads((S.RUNS / RUN / f'{b}_log.json').read_text())
    pick = {k: [] for k in ['FULL', 'HALF', 'HALF_long', 'HALF_short', 'CAP6'] + [f'EP{k}' for k in CURVE]}
    t12 = RUN.endswith('_t12'); rl = S.RUNS / REF / f'{b}_log.json'
    Eo = {r['seed']: max(1, int(round(r['best_epoch'] * 1.1))) for r in json.loads(rl.read_text())} if t12 and rl.exists() else {}
    if Eo: pick.update({'ES': [], 'AVG4_6': [], 'AVG10_12': []})
    for i in lg:
        P = z[f's{i["seed"]}'].astype(np.float64); tags = [g for g, _ in i['traj']]; E = int(i['best_epoch'])
        ep = lambda k: P[tags.index(f'ep{min(E, k)}')]
        full, half = ep(E), P[tags.index('half')]
        pick['FULL'].append(full); pick['HALF'].append(half); pick['CAP6'].append(ep(6))
        pick['HALF_long'].append(half if E >= 7 else full); pick['HALF_short'].append(half if E < 7 else full)
        for k in CURVE: pick[f'EP{k}'].append(ep(k))
        if Eo:
            pick['ES'].append(ep(Eo[i['seed']])); pick['AVG4_6'].append(np.mean([ep(k) for k in (4, 5, 6)], 0)); pick['AVG10_12'].append(np.mean([ep(k) for k in (10, 11, 12)], 0))
    d = pd.DataFrame({'t': [S.tpos[x] for x in z['feature_date']], 'j': z['stock'].astype(int), **{k: np.mean(v, 0) for k, v in pick.items()}})
    r = S.member(REF, b)
    if r is not None: d = d.join(r.rename('REF'), on=['t', 'j'])
    return d, [int(i['best_epoch']) for i in lg]


def score(p, y, X, vol):
    n = len(p); zp = S.zrank(p); o = np.argsort(p)
    top = o[-int(n * 0.3):]; t10 = o[-(n // 10):]
    return {'ic': S.ric(p, y), 'nic': S.ric(S.resid(zp, X), y), 'head_ic': S.ric(p[top], y[top]), 'top_vol': float(np.nanmean(vol[t10]))}


def main():
    OUT.mkdir(parents=True, exist_ok=True); rows = []; eps = {}
    for b in S.IS_BLOCKS + [S.OOS]:
        v = variants(b)
        if v is None: continue
        d, eps[b] = v; names = [c for c in d.columns if c not in ('t', 'j')]
        for t in np.sort(d.t.unique())[::5]:
            g = d[d.t == t]; j = g.j.to_numpy(); u = S.univ[t, j]; g, j = g[u], j[u]
            y = S.Y10[t, j]; m = np.isfinite(y)
            if m.sum() < 100: continue
            g, j, y = g[m], j[m], y[m]; X = S.design(t, j)
            vol = np.asarray(S.STY[t, j, 1], dtype=float); vol = (vol - np.nanmean(vol)) / (np.nanstd(vol) + 1e-12)
            for c in names:
                p = g[c].to_numpy()
                if np.isfinite(p).all(): rows.append({'block': b, 't': t, 'var': c, **score(p, y, X, vol)})
            if 'REF' in names and np.isfinite(g.REF).all(): rows[-1]['corr_full'] = S.ric(g.REF.to_numpy(), g.FULL.to_numpy())
    w = pd.DataFrame(rows); w.to_csv(OUT / 'weekly.csv.gz', index=False)
    pd.set_option('display.width', 250)
    print('refit epochs per seed:', eps)
    IS = w[w.block.isin(S.IS_BLOCKS)]
    print('\n== in-sample means'); print(IS.groupby('var')[METRICS].mean().loc[[c for c in MAIN + ['REF'] + [f'EP{k}' for k in CURVE] if c in set(IS['var'])]].round(4).to_string())
    blk = w.groupby(['block', 'var'])[METRICS].mean(); blk.to_csv(OUT / 'blocks.csv')
    for mtr in ['head_ic', 'nic', 'ic', 'top_vol']:
        print(f'\n== {mtr} by block'); print(blk[mtr].unstack('var')[[c for c in MAIN + ['REF'] if c in set(w['var'])]].round(4).to_string())
    out = []
    for a, r in PAIRS:
        if a not in set(w['var']) or r not in set(w['var']): continue
        for per, sel in [('IS', w.block.isin(S.IS_BLOCKS)), ('OOS', w.block == S.OOS)]:
            x = w[sel & (w['var'] == a)].set_index(['block', 't'])[METRICS]; y = w[sel & (w['var'] == r)].set_index(['block', 't'])[METRICS]
            dlt = (x - y).dropna()
            if not len(dlt): continue
            bd = dlt.groupby('block').mean()
            for mtr in METRICS:
                out.append({'pair': f'{a}-{r}', 'period': per, 'metric': mtr, 'mean': dlt[mtr].mean(), 't_week': dlt[mtr].mean() / dlt[mtr].std() * np.sqrt(len(dlt)),
                            'blocks_pos': int((bd[mtr] > 0).sum()), 'blocks': len(bd), 'weeks': len(dlt)})
    c = pd.DataFrame(out); c.to_csv(OUT / 'contrasts.csv', index=False)
    print('\n== contrasts (paired by week; blocks_pos = half-years with a positive mean difference)'); print(c.round(4).to_string(index=False))
    if 'corr_full' in w: print('\nFULL vs REF rank corr by block:', w.dropna(subset=['corr_full']).groupby('block').corr_full.mean().round(3).to_dict())


if __name__ == '__main__':
    main()
