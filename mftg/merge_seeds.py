"""Per-seed runs -> one run in train_mftg.py's layout, and the 2026H2 block as the first month of 2026H2X.

The intraday members are trained as one process per (block, seed) so that a cut-off instance loses little; each such run
holds <block>_pred.npz with a single row of seed_preds. merge puts the seeds of a block back together (pred = mean of
seed_preds, the same as a multi-seed run writes). 2026H2 and 2026H2X share one fit, so only 2026H2X is trained.
usage: merge_seeds.py merge DST SRC [SRC ...]   runs relative to runs/mftg; blocks every SRC has and DST lacks are written
       merge_seeds.py h2 RUN [RUN ...]          RUN/2026H2_{pred.npz,log.json} = RUN/2026H2X cut at 2026-07-31
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from common import RUNS

KEYS = ('feature_date', 'stock', 'stock_code')
H2_END = 20260731


def merge_block(srcs, blk):
    zs = [np.load(s / f'{blk}_pred.npz') for s in srcs]
    for z in zs[1:]:
        for k in KEYS: assert np.array_equal(z[k], zs[0][k]), (blk, k)
    P = np.concatenate([z['seed_preds'] for z in zs]).astype(np.float32)
    assert np.isfinite(P).all(), blk
    logs = [x for s in srcs for x in json.loads((s / f'{blk}_log.json').read_text())]
    assert len(logs) == len(P) and len({x['seed'] for x in logs}) == len(logs), (blk, [x['seed'] for x in logs])
    return dict(pred=P.mean(0).astype(np.float32), **{k: zs[0][k] for k in KEYS}, seed_preds=P), logs


def cut_h2(o):
    m = o['feature_date'] <= H2_END
    return dict(pred=o['pred'][m], **{k: o[k][m] for k in KEYS}, seed_preds=o['seed_preds'][:, m])


def save(dst, blk, o, logs):
    dst.mkdir(parents=True, exist_ok=True)
    np.savez(dst / f'{blk}_pred.npz', **o); (dst / f'{blk}_log.json').write_text(json.dumps(logs, indent=1, default=str))


def main(root=RUNS):
    op, args = sys.argv[1], sys.argv[2:]
    if op == 'merge':
        dst, srcs = root / args[0], [root / a for a in args[1:]]
        blocks = sorted(set.intersection(*[{f.name[:-9] for f in s.glob('*_pred.npz') if f.stat().st_size} for s in srcs]))
        for blk in blocks:
            if (dst / f'{blk}_pred.npz').exists(): continue
            o, logs = merge_block(srcs, blk); save(dst, blk, o, logs)
            print('merged', args[0], blk, o['seed_preds'].shape, [(x['seed'], x['best_epoch'], round(x['val_ic'], 4)) for x in logs])
    elif op == 'h2':
        for a in args:
            d = root / a
            if (d / '2026H2_pred.npz').exists() or not (d / '2026H2X_pred.npz').exists(): continue
            o = cut_h2(dict(np.load(d / '2026H2X_pred.npz'))); save(d, '2026H2', o, json.loads((d / '2026H2X_log.json').read_text()))
            print('2026H2 from 2026H2X', a, o['pred'].shape)
    else: raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
