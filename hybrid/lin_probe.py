"""Linear probe: how much signal do the selected mach factors carry on their own, with the e2e block layout (CPU).

Per block (same windows as mftg/train_mftg.py BLOCKS), ridge on the packed factors (rank-gauss, missing = 0):
  label     the dDMV label: rank-gauss of y10 / std of the last 20 daily log returns, then residual on SW-1 industry dummies +
            log circ mv (= --vol_label 20 --neutral 1), standardised per day
  training  feature dates from --train_start, label end (t + 10 trading days) <= the block's train_label_end -> fit per ridge
            strength; pick the strength with the best mean daily RankIC (raw y10) on the block's validation year; refit on
            everything with label end <= val_label_end (= --refit 1); predict every test date of the block
  speed     X'X and X'y are accumulated once over all days into buckets between the sorted cut-off dates, so every block's
            training set is a prefix sum (one pass over the 13 GB pack for training, one for validation, one for test)
Output: <out>/<name>/<block>_pred.npz (pred, feature_date, stock, stock_code: same layout as train_mftg.py) + probe.json
        (strength, validation IC per strength, training days / rows per block).
usage: python hybrid/lin_probe.py [--keep panel/keep_r05.txt] [--name linR660] [--jobs 16]
"""
import argparse, json, os, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri

W = Path(os.environ.get('MFTG_HYBRID', 'build/hybrid'))
BLOCKS = [  # name, test_start, test_end, val_start, val_label_end, train_label_end  (= mftg/train_mftg.py)
    ('2022H2', 20220701, 20221231, 20210701, 20220630, 20210630),
    ('2023H1', 20230101, 20230630, 20220101, 20221231, 20211231),
    ('2023H2', 20230701, 20231231, 20220701, 20230630, 20220630),
    ('2024H1', 20240101, 20240630, 20230101, 20231231, 20221231),
    ('2024H2', 20240701, 20241231, 20230703, 20240628, 20230630),
    ('2025H1', 20250101, 20250630, 20240101, 20241231, 20231229),
    ('2025H2', 20250701, 20251231, 20240701, 20250630, 20240628),
    ('2026H1', 20260101, 20260630, 20250101, 20251231, 20241231),
    ('2026H2X', 20260701, 20260910, 20250701, 20260630, 20250630),
]
LAMS = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]         # added to the diagonal of X'X / n (factors have variance <= 1)
H = 10
G = {}


def init(pack, keep, data):
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    G['X'] = np.load(pack, mmap_mode='r'); G['keep'] = keep
    G['univ'] = np.load(data / 'univ.npy', mmap_mode='r'); G['y'] = np.load(data / 'y10.npy', mmap_mode='r')
    G['ind'] = np.load(data / 'industry.npy', mmap_mode='r'); G['lmv'] = np.load(data / 'log_circ_mv.npy', mmap_mode='r')
    G['daily'] = np.load(data / 'daily.npy', mmap_mode='r')


def feats(t, idx):
    x = np.asarray(G['X'][t], np.float32)[idx]
    return x[:, G['keep']] if G['keep'] is not None else x


def label_day(t):
    """(idx, standardised neutral risk-adjusted label, raw y10) for date t, or None."""
    y = np.asarray(G['y'][t], np.float64); m = np.asarray(G['univ'][t], bool) & np.isfinite(y)
    idx = np.where(m)[0]
    if len(idx) < 100: return None
    r = np.asarray(G['daily'][t - 19:t + 1, idx, 3], np.float64)
    sd = np.maximum(np.nan_to_num(r).std(0), 0.005)
    z = ndtri((pd.Series(y[idx] / sd).rank().to_numpy() - 0.5) / len(idx)); z = (z - z.mean()) / (z.std() + 1e-9)
    ind = np.asarray(G['ind'][t, idx]); A = [np.ones(len(idx))] + [(ind == k).astype(float) for k in np.unique(ind[ind >= 0])]
    lm = np.asarray(G['lmv'][t, idx], np.float64); lm = np.where(np.isfinite(lm), lm, np.nanmean(lm)); A.append((lm - lm.mean()) / (lm.std() + 1e-9))
    A = np.stack(A, 1); beta, *_ = np.linalg.lstsq(A, z, rcond=None); z = z - A @ beta
    return idx, z / (z.std() + 1e-9), y[idx]


def acc(args):
    """Sum X'X, X'y, n over a chunk of (day, bucket) pairs -> per-bucket arrays."""
    pairs, nb, K = args
    xx = np.zeros((nb, K, K)); xy = np.zeros((nb, K)); n = np.zeros(nb)
    for t, k in pairs:
        L = label_day(t)
        if L is None: continue
        idx, z, _ = L; x = feats(t, idx)
        xx[k] += (x.T @ x).astype(np.float64); xy[k] += x.T.astype(np.float64) @ z; n[k] += len(idx)
    return xx, xy, n


def rank_ic(p, y):
    a = pd.Series(p).rank().to_numpy(); b = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(a, b)[0, 1])


def val_ic(args):
    """Daily RankIC (raw y10) of every candidate weight vector on one validation day."""
    t, Wm = args
    L = label_day(t)
    if L is None: return t, None
    idx, _, y = L; P = feats(t, idx) @ Wm
    return t, [rank_ic(P[:, j], y) for j in range(P.shape[1])]


def predict(args):
    t, w = args
    idx = np.where(np.asarray(G['univ'][t], bool))[0]
    return t, idx, (feats(t, idx) @ w).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', default=str(W / 'pack' / 'extra.npy')); ap.add_argument('--keep', default='')
    ap.add_argument('--data', default=str(W / 'e2e')); ap.add_argument('--out', default=str(Path.home() / 'projects/MFTG/runs/mftg/hybrid'))
    ap.add_argument('--name', default='linR660'); ap.add_argument('--train_start', type=int, default=20200401)
    ap.add_argument('--stride', type=int, default=2); ap.add_argument('--jobs', type=int, default=16)
    a = ap.parse_args(); t0 = time.time()
    log = lambda *s: print(f'[{time.time() - t0:6.0f}s]', *s, flush=True)
    data = Path(a.data); pack = Path(a.pack)
    names = json.loads((pack.parent / 'extra_names.json').read_text())
    keep = None
    if a.keep:
        want = [l.strip() for l in Path(a.keep).read_text().split() if l.strip()]; pos = {n: i for i, n in enumerate(names)}
        keep = np.array([pos[n] for n in want]); names = want
    K = len(names)
    ax = np.load(data / 'axes.npz', allow_pickle=True); dint = pd.to_datetime(ax['dates']).strftime('%Y%m%d').astype(int).to_numpy()
    codes = ax['codes']; T = len(dint)
    lend = np.array([dint[t + H] if t + H < T else 99999999 for t in range(T)])
    cand = np.arange(20, T); cand = cand[dint[cand] >= a.train_start]
    cuts = sorted({b[5] for b in BLOCKS} | {b[4] for b in BLOCKS}); ci = {c: i for i, c in enumerate(cuts)}
    tr_days = cand[lend[cand] <= cuts[-1]][::a.stride]
    bucket = np.searchsorted(cuts, lend[tr_days])                  # first cut-off >= label end
    pairs = list(zip(tr_days.tolist(), bucket.tolist()))
    chunks = [pairs[i::a.jobs * 4] for i in range(a.jobs * 4)]
    with Pool(a.jobs, initializer=init, initargs=(pack, keep, data)) as pool:
        xx = np.zeros((len(cuts), K, K)); xy = np.zeros((len(cuts), K)); n = np.zeros(len(cuts))
        for r in pool.imap_unordered(acc, [(c, len(cuts), K) for c in chunks]):
            xx += r[0]; xy += r[1]; n += r[2]
        log('accumulated', len(tr_days), 'days', int(n.sum()), 'rows', K, 'factors')
        cxx, cxy, cn = np.cumsum(xx, 0), np.cumsum(xy, 0), np.cumsum(n)
        solve = lambda c, lam: np.linalg.solve(cxx[ci[c]] / cn[ci[c]] + lam * np.eye(K), cxy[ci[c]] / cn[ci[c]])
        # validation: models fit on labels up to train_label_end, scored on the validation year
        Wv = {b[0]: np.stack([solve(b[5], l) for l in LAMS], 1) for b in BLOCKS}
        jobs = []
        for b in BLOCKS:
            va = cand[(dint[cand] >= b[3]) & (lend[cand] <= b[4])][::a.stride]
            jobs += [(b[0], t) for t in va]
        vic = {b[0]: [] for b in BLOCKS}
        for (bn, _), (t, ics) in zip(jobs, pool.imap(val_ic, [(t, Wv[bn]) for bn, t in jobs], chunksize=8)):
            if ics is not None: vic[bn].append(ics)
        info = {}
        for b in BLOCKS:
            m = np.nanmean(np.array(vic[b[0]]), 0); j = int(np.nanargmax(m))
            info[b[0]] = {'lam': LAMS[j], 'val_ic': dict(zip(map(str, LAMS), np.round(m, 4).tolist())),
                          'n_rows_refit': int(cn[ci[b[4]]]), 'n_rows_train': int(cn[ci[b[5]]])}
            log(b[0], 'val IC by strength', info[b[0]]['val_ic'], '-> lam', LAMS[j])
        od = Path(a.out) / a.name; od.mkdir(parents=True, exist_ok=True)
        for b in BLOCKS:
            w = solve(b[4], info[b[0]]['lam'])
            test = np.where((dint >= b[1]) & (dint <= b[2]))[0]
            P, F, S = [], [], []
            for t, idx, p in pool.imap(predict, [(t, w) for t in test], chunksize=4):
                P.append(p); S.append(idx.astype(np.int32)); F.append(np.full(len(idx), dint[t], np.int32))
            S = np.concatenate(S)
            np.savez(od / f'{b[0]}_pred.npz', pred=np.concatenate(P), feature_date=np.concatenate(F), stock=S, stock_code=codes[S].astype('U12'))
            info[b[0]]['top_w'] = [names[i] for i in np.argsort(-np.abs(w))[:15]]
            log(b[0], 'test days', len(test))
    (od / 'probe.json').write_text(json.dumps({'args': vars(a), 'blocks': info}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
