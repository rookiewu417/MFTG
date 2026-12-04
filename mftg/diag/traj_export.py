"""Member prediction files from the refit-trajectory runs, one per variant, so that sig_eval.py can score ensembles built from them.

Written 2026-12-04 after the Daily-Neu_tj result and before the dDMV_tj / H256_tj / C800_tj results existed.  Variants as in
traj_eval.py: FULL (every seed at its full refit length), HALF (half of the gradient steps), CAP6 (min(E, 6) epochs).
Ensemble contrasts fixed here (same seeds 7, 11, 42 everywhere; intraday members are the normal mach runs, unchanged):
  NEU4x = Daily-Neu_tj + H256_tj + C800_tj + mach/Full-Neu          CAND3x = dDMV_tj + H256_tj + C800_tj + mach/fVOLf
  each as FULL / HALF / CAP6, plus two mixed ones: only the plain daily members shortened (dDMV_tj kept FULL).
Judged as before: head IC and neutral IC together, paired with the FULL ensemble, 8 in-sample half-years; 2026H2X for the record.

Usage: pixi run python mftg/diag/traj_export.py        -> runs/mftg/_merge/traj/<member>_<VARIANT>/<block>_pred.npz
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'shared'))
from common import RUNS

for run in ['Daily-Neu_tj', 'H256_tj', 'C800_tj', 'dDMV_tj']:
    src = RUNS / 'mach' / run
    for f in sorted(src.glob('*_traj_pred.npz')):
        b = f.name[:-14]; z = np.load(f); lg = json.loads((src / f'{b}_log.json').read_text())
        pick = {'FULL': [], 'HALF': [], 'CAP6': []}
        for i in lg:
            P = z[f's{i["seed"]}'].astype(np.float32); tags = [g for g, _ in i['traj']]; E = int(i['best_epoch'])
            pick['FULL'].append(P[tags.index(f'ep{E}')]); pick['HALF'].append(P[tags.index('half')]); pick['CAP6'].append(P[tags.index(f'ep{min(E, 6)}')])
        for v, ps in pick.items():
            dst = RUNS / '_merge' / 'traj' / f'{run[:-3]}_{v}'; dst.mkdir(parents=True, exist_ok=True)
            np.savez(dst / f'{b}_pred.npz', pred=np.mean(ps, 0).astype(np.float32), feature_date=z['feature_date'], stock=z['stock'], seed_preds=np.stack(ps))
    print(run, len(list(src.glob('*_traj_pred.npz'))), 'blocks')
