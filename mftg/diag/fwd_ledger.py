"""Forward-tracking ledger.  Written 2026-12-07, before any trading day after the 2026-11-25 panel end was looked at.

What is frozen: the 2026H2X fits of every member (weights in runs/mftg/mach/<run>/2026H2X_s*.pt).  Each month (first time: early January 2027, together
with the routine retrain for the 2027H1 window):
  1. rebuild the panel to the new end into a separate directory, the 2026-11-25 pack stays as it is:
       MFTG_OUT=build/mach_fwd MFTG_CAL_END=<last day> : build-base, build-mftg, build-intra15s, build-styles, mftg/build_sty6.py, mftg/build_sty14.py,
       hybrid/build_pack.py --stage panels, then --stage pack with the EXISTING build/mach/hybrid/main.txt (the factor list is frozen, not re-screened)
  2. predict only, nothing is trained:   train_mftg.py --blocks 2026H2F --load_model runs/mftg/mach/<run> --load_block 2026H2X --out runs/mftg/fwd <the run's options>
       daily members on CPU (--device cpu --amp 0; checked 2026-12-07 on the old panel: the replay equals the stored 2026H2X predictions, daily rank
       correlation >= 0.99999, 2 minutes per 3-seed member);  fVOLf_k* and Full-Neu_k* need a GPU
  3. this script.  It first compares the replayed predictions with the stored 2026H2X ones on the days both have (a revision of old data in the store
     would show here), then appends the new weekly rows; weeks already in the ledger are never recomputed.
Ensembles (a slot = runs averaged into one vote; the same composition as the merged members used so far):
  NEU4   Daily-Neu | H256 | C800 | Full-Neu(k7,k11,k42)                 CAND   dDMV(3 sets) | H256(2 sets) | C800(2 sets) | fVOLf(k7,k11,k42)
  FACT   CAND + hR1(3 sets)                                             NEU4c / CANDc  the same with the 6-epoch models of Daily-Neu, H256, C800 (_c6)
Weekly cross-sections as in sig_eval.py (every 5th prediction day from 2026-07-01), tradable universe, y10.  Style-free metrics use the rank-gauss
convention (conv_table.py).  Metrics kept: ic, head_ic, nic5, nic (pure IC), H_res, e10r, L_res, e1r, tvr, top_vol.
Questions, each counted from the first signal day whose label nobody had seen when the thing in question was chosen:
  Q1  CAND - NEU4                    from 2026-09-16  (the candidate was chosen on data to 09-10; the cross-sections 09-16 .. 11-05 are already in TRACKS)
  Q2  NEU4c - NEU4,  CANDc - CAND    from 2026-11-11  (the 6-epoch cap came out of the 2026H2X window as known on 12-04: labels to 11-10)
  Q3  FACT - CAND                    from 2026-11-11  (the factor version was fixed on 12-06 with the same data)
Rules, fixed here:
  Q2  decided at the routine retrain: the cap on the plain daily members (Daily-Neu, H256, C800) is used for the new fit when, over at least 4 clean
      weekly cross-sections, (a) the full-length models' top-decile volatility exposure, averaged over the three members, is positive and the capped
      models' is negative, and (b) NEU4c - NEU4 is not negative on raw IC and on head IC.  Otherwise the cap is not used and the question goes to the
      next window.  (The cap is a guardrail against the style flip of long-trained models, so the exposure is the criterion; no IC gain is expected.)
  Q1, Q3  no verdict from a few weeks: at the in-sample size and weekly spread a t of 2 needs about 25 weeks for the pure IC of Q3, about 40 for its
      hinge IC and about 190 for the raw / neutral IC of Q1.  The differences are recorded every month.  Alarm only: with >= 12 clean weeks, a pure-IC
      difference (Q3) or raw-IC difference (Q1) whose 4-week-block t is below -2 is reported as the in-sample finding failing forward.
  Levels of every ensemble are recorded too: a head that turns (head IC, top-decile exposure) shows within weeks.
After the retrain for 2027H1 the same ensembles, questions and rules continue on the new window's predictions (block 2027H1, root as given).
Usage: MFTG_OUT=build/mach_fwd pixi run python -W ignore mftg/diag/fwd_ledger.py [--root fwd] [--block 2026H2F] [--ledger DIR]   -> runs/mftg/_sig_eval/fwd/
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')     # one BLAS thread per pool worker: 9 workers x 12 threads made these scripts 30x slower
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.argv, ARGV = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import conv_table as CT
AE, HE, S = CT.AE, CT.HE, CT.S
ap = argparse.ArgumentParser(); ap.add_argument('--root', default='fwd'); ap.add_argument('--block', default='2026H2F'); ap.add_argument('--ledger', default=str(S.RUNS / '_sig_eval' / 'fwd'))
A = ap.parse_args(ARGV); F = A.root; OUT = Path(A.ledger)
def sl(*runs): return [f'{F}/{r}' for r in runs]
FN = sl('Full-Neu_k7', 'Full-Neu_k11', 'Full-Neu_k42'); FV = sl('fVOLf_k7', 'fVOLf_k11', 'fVOLf_k42'); DM = sl('dDMV', 'dDMV_s2', 'dDMV_s3')
SPECS = {'NEU4': [sl('Daily-Neu'), sl('H256'), sl('C800'), FN], 'CAND': [DM, sl('H256', 'H256_s2'), sl('C800', 'C800_s2'), FV],
         'NEU4c': [sl('Daily-Neu_c6'), sl('H256_c6'), sl('C800_c6'), FN], 'CANDc': [DM, sl('H256_c6', 'H256_s2_c6'), sl('C800_c6', 'C800_s2_c6'), FV],
         **{f'm_{k}': [sl(r)] for k, r in [('DN', 'Daily-Neu'), ('H', 'H256'), ('C', 'C800'), ('DNc', 'Daily-Neu_c6'), ('Hc', 'H256_c6'), ('Cc', 'C800_c6')]}}
SPECS['FACT'] = SPECS['CAND'] + [sl('hR1', 'hR1_s2', 'hR1_s3')]
QUESTIONS = [('Q1', 'CAND', 'NEU4', 20260916), ('Q2', 'NEU4c', 'NEU4', 20261111), ('Q2', 'CANDc', 'CAND', 20261111), ('Q3', 'FACT', 'CAND', 20261111)]
M = CT.METRICS


def replay_check():
    """Replayed predictions against the stored 2026H2X ones, on the rows both have: minimum daily rank correlation per run."""
    out = {}
    for r in sorted({m for slots in SPECS.values() for s in slots for m in s}):
        a, b = S.member(r.replace(f'{F}/', 'mach/', 1), '2026H2X'), S.member(r, A.block)
        if a is None or b is None or F == 'mach': continue
        d = pd.concat([a.rename('a'), b.rename('b')], axis=1).dropna()
        out[r] = float(d.groupby(level=0).apply(lambda g: np.corrcoef(g.a.rank(), g.b.rank())[0, 1]).min())
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
    rc = replay_check()
    if rc: print('replay vs stored 2026H2X, minimum daily rank correlation:', {k: round(v, 5) for k, v in rc.items()}); assert min(rc.values()) > 0.99, 'replayed predictions differ from the stored ones'
    w = CT.eval_block(A.block, SPECS, ['gauss']).drop(columns='conv'); w['date'] = S.dint[w.t.to_numpy()]
    f = OUT / 'ledger.csv'; old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=w.columns)
    key = set(zip(old['var'], old['date'])); new = w[[k not in key for k in zip(w['var'], w['date'])]]
    if len(old):        # weeks already recorded must come out the same again (same frozen models, same days)
        chk = old.merge(w, on=['var', 'date'], suffixes=('', '_now')); dmax = float((chk['nic'] - chk['nic_now']).abs().max()) if len(chk) else 0.0
        print('weeks already in the ledger recomputed: largest change of the pure IC', round(dmax, 5))
    led = pd.concat([old, new], ignore_index=True); led.to_csv(f, index=False); print('ledger rows', len(led), '(new', len(new), ') last signal day', int(led.date.max()) if len(led) else None)
    for q, a, b, start in QUESTIONS:
        x = led[(led['var'] == a) & (led.date >= start)].set_index('date')[M]; y = led[(led['var'] == b) & (led.date >= start)].set_index('date')[M]
        d = (x - y).dropna().sort_index(); n = len(d)
        if n == 0: print(f'\n{q} {a} - {b}: no clean week yet (from {start})'); continue
        se = {m: CT.HE.mbb_se(d[m]) if n > 20 else (d[m].std(ddof=1) / np.sqrt(n) * np.sqrt(2) if n > 1 else np.nan) for m in M}     # short series: plain s.e. times sqrt(2) for the y10 overlap
        t = pd.DataFrame({'mean': d.mean(), 't': [d[m].mean() / se[m] if se[m] else np.nan for m in M], 'weeks_pos': (d > 0).sum()})
        print(f'\n{q} {a} - {b}: {n} clean weekly cross-sections {int(d.index.min())} .. {int(d.index.max())}'); print(t.round(4).T.to_string())
        if q == 'Q3' and n >= 12 and t.loc['nic', 't'] < -2: print('ALARM: the factor version is below the candidate on pure IC going forward')
        if q == 'Q1' and n >= 12 and t.loc['ic', 't'] < -2: print('ALARM: the candidate is below the baseline on raw IC going forward')
    c = led[led.date >= 20261111]; n = c[c['var'] == 'NEU4'].date.nunique()
    if n:
        full = c[c['var'].isin(['m_DN', 'm_H', 'm_C'])].top_vol.mean(); cap = c[c['var'].isin(['m_DNc', 'm_Hc', 'm_Cc'])].top_vol.mean()
        dd = (c[c['var'] == 'NEU4c'].set_index('date')[['ic', 'head_ic']] - c[c['var'] == 'NEU4'].set_index('date')[['ic', 'head_ic']]).mean()
        ok = n >= 4 and full > 0 and cap < 0 and dd.ic >= 0 and dd.head_ic >= 0
        print(f'\nQ2 rule: clean weeks {n}; top-decile volatility exposure full {full:+.2f} / capped {cap:+.2f}; NEU4c - NEU4 raw IC {dd.ic:+.4f}, head IC {dd.head_ic:+.4f} ->',
              'use the 6-epoch cap in the new fit' if ok else 'cap not used (or fewer than 4 clean weeks)')
    print('\nlevels, clean weeks from 2026-11-11:' if n else '\nlevels, all recorded weeks:'); print((c if n else led).groupby('var')[M].mean().round(4).to_string())


if __name__ == '__main__':
    main()
