"""Check of the 6-epoch 2026H2X runs (runs/mftg/mach/<member>_c6, train_mftg.py --traj 6,6,6 --save_model 1; 2026-12-05).

The saved models are the ones the refit-trajectory experiment evaluated: per seed, the run's final prediction (z-scored per date) against the
epoch-6 snapshot of runs/mftg/mach/<member>_tj.  The second seed sets (H256_s2, C800_s2) have no trajectory run; only seeds, epochs and model
files are listed for them.

Usage: pixi run python mftg/diag/c6_check.py
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'shared'))
from common import RUNS

for m in ['Daily-Neu', 'H256', 'C800', 'H256_s2', 'C800_s2']:
    d = RUNS / 'mach' / f'{m}_c6'; z = np.load(d / '2026H2X_pred.npz'); lg = json.loads((d / '2026H2X_log.json').read_text()); fd = z['feature_date']
    msg = f'{m}_c6 seeds {[i["seed"] for i in lg]} epochs {[i["best_epoch"] for i in lg]} rows {len(fd)} dates {fd.min()}-{fd.max()} models {sorted(f.name for f in d.glob("*.pt"))}'
    tj = RUNS / 'mach' / f'{m}_tj'
    if (tj / '2026H2X_traj_pred.npz').exists():
        t = np.load(tj / '2026H2X_traj_pred.npz'); tl = json.loads((tj / '2026H2X_log.json').read_text())
        assert np.array_equal(fd, t['feature_date']) and np.array_equal(z['stock'], t['stock'])
        for k, i in enumerate(lg):
            tags = [g for g, _ in next(x for x in tl if x['seed'] == i['seed'])['traj']]
            a = t[f's{i["seed"]}'][tags.index('ep6')].astype(np.float64); p = z['seed_preds'][k].astype(np.float64); zz = np.empty_like(p)
            for day in np.unique(fd): s = fd == day; zz[s] = (p[s] - p[s].mean()) / (p[s].std() + 1e-9)
            msg += f' | s{i["seed"]} vs epoch-6 snapshot: max abs diff {np.abs(zz - a).max():.4f} corr {np.corrcoef(zz, a)[0, 1]:.6f}'
    print(msg)
