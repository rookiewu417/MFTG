import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import merge_seeds


def _run(d, blk, seeds, rng, fd):
    d.mkdir(parents=True)
    P = rng.normal(size=(len(seeds), len(fd))).astype(np.float32)
    np.savez(d / f'{blk}_pred.npz', pred=P.mean(0), feature_date=fd, stock=np.arange(len(fd)), stock_code=np.array(['x'] * len(fd)), seed_preds=P)
    (d / f'{blk}_log.json').write_text(json.dumps([{'seed': s, 'best_epoch': 1, 'val_ic': 0.1} for s in seeds]))
    return P


def test_merge_and_h2(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    fd = np.array([20260701, 20260731, 20260803, 20261125])
    Ps = [_run(tmp_path / f'm_k{s}', '2026H2X', [s], rng, fd) for s in (7, 11, 42)]
    monkeypatch.setattr(sys, 'argv', ['x', 'merge', 'm', 'm_k7', 'm_k11', 'm_k42']); merge_seeds.main(tmp_path)
    z = np.load(tmp_path / 'm' / '2026H2X_pred.npz')
    assert z['seed_preds'].shape == (3, 4) and np.array_equal(z['seed_preds'], np.concatenate(Ps))
    assert np.allclose(z['pred'], np.concatenate(Ps).mean(0))
    assert [x['seed'] for x in json.loads((tmp_path / 'm' / '2026H2X_log.json').read_text())] == [7, 11, 42]
    monkeypatch.setattr(sys, 'argv', ['x', 'h2', 'm']); merge_seeds.main(tmp_path)
    h = np.load(tmp_path / 'm' / '2026H2_pred.npz')
    assert list(h['feature_date']) == [20260701, 20260731] and np.array_equal(h['seed_preds'], z['seed_preds'][:, :2])
