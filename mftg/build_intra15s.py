"""Intraday inputs from mach's 15-second store (2020-01-02 onward) on the MFTG axes.

<OUT>/mftg/intra.npy [T, N, 48, 5] fp16  rows from INTRA15S_START on (earlier rows: mftg/build_mftg.py, lake 5-min bars)
<OUT>/mftg/flow.npy  [T, N, 48, 2] fp16  order-flow channels (rows before INTRA15S_START stay 0)
Bar and channel definitions: mftg/bars15s.py. Days missing from the 15s store stay 0 and are listed at the end.
Needs mach's compiled core, so it runs in mach's environment (numpy only otherwise):
  pixi run --manifest-path ~/projects/mach/pixi.toml python mftg/build_intra15s.py [--workers 6]
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MACH, OUT, SHARED, INTRA15S_START
import machio
from bars15s import aggregate

E = OUT / 'mftg'


def open_or_create(path, shape):
    if not path.exists(): np.lib.format.open_memmap(path, mode='w+', dtype=np.float16, shape=shape).flush()
    a = np.load(path, mmap_mode='r+')
    assert a.shape == shape and a.dtype == np.float16, f'{path}: {a.shape} {a.dtype}, expected {shape} fp16 (rebuild after an axis change)'
    return a


def init(cols_of_mach):
    global R, PC, COL, INTRA, FLOW
    from mach import _core
    R = _core.Reader15s(str(MACH / 'intraday15s'))
    PC = machio.panel('pre_close')
    COL = cols_of_mach
    INTRA = np.load(E / 'intra.npy', mmap_mode='r+'); FLOW = np.load(E / 'flow.npy', mmap_mode='r+')


def job(args):
    t, i, mrow = args
    from mach import _core
    g = R.decode_day(i, _core.F_ALL)
    gc = np.asarray(R.codes(i))                                 # mach code column of each decoded row
    j = COL[gc]; ok = j >= 0
    pc = np.asarray(PC[mrow], np.float64)[gc] * 100.0           # 15s prices are integer cents
    X, F = aggregate(g['valid'], g['open'], g['high'], g['low'], g['close'], g['vol'], g['amount'], g['transactions'], g['buy_volume'], pc)
    xi = np.zeros(INTRA.shape[1:], np.float16); fi = np.zeros(FLOW.shape[1:], np.float16)
    xi[j[ok]] = X[ok]; fi[j[ok]] = F[ok]
    INTRA[t] = xi; FLOW[t] = fi
    return t, int(ok.sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    from mach import _core
    ax = np.load(SHARED / 'axes.npz', allow_pickle=True)
    dint = np.array([int(str(d)[:10].replace('-', '')) for d in ax['dates'].astype('datetime64[D]')])
    codes = list(ax['codes']); T, N = len(dint), len(codes)
    E.mkdir(parents=True, exist_ok=True)
    open_or_create(E / 'intra.npy', (T, N, 48, 5)); open_or_create(E / 'flow.npy', (T, N, 48, 2))
    mpos = {c: k for k, c in enumerate(machio.codes())}
    cols = np.full(len(mpos) + 64, -1, np.int64)                 # mach column -> MFTG column
    for jj, c in enumerate(codes): cols[mpos[c]] = jj
    rdates = np.asarray(_core.Reader15s(str(MACH / 'intraday15s')).dates())
    cal = machio.calendar()
    start = int(INTRA15S_START.replace('-', ''))
    todo, missing = [], []
    for t in np.flatnonzero(dint >= start):
        i = int(np.searchsorted(rdates, dint[t]))
        if i < len(rdates) and rdates[i] == dint[t]: todo.append((int(t), i, int(np.searchsorted(cal, dint[t]))))
        else: missing.append(int(dint[t]))
    print(f'days {len(todo)} from the 15s store ({rdates[0]}..{rdates[-1]}), {len(missing)} axis days missing there: {missing[:20]}', flush=True)
    t0 = time.time(); done = 0; cover = {}
    with mp.get_context('fork').Pool(a.workers, initializer=init, initargs=(cols,)) as pool:
        for t, n in pool.imap_unordered(job, todo, chunksize=4):
            done += 1; cover[t] = n
            if done % 200 == 0: print(f'{done}/{len(todo)} {dint[t]} stocks {n} {time.time() - t0:.0f}s', flush=True)
    tr = np.load(SHARED / 'base' / 'traded.npy', mmap_mode='r')
    low = [(int(dint[t]), n, int(tr[t].sum())) for t, n in sorted(cover.items()) if n < 0.9 * tr[t].sum()]
    print(f'done in {time.time() - t0:.0f}s; days with 15s rows for < 90% of traded stocks: {low}', flush=True)


if __name__ == '__main__':
    main()
