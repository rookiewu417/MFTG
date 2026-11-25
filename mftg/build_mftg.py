"""End-to-end track inputs (raw market data only, no factor formulas) on the MFTG axes.

<OUT>/mftg/daily.npy  [T, N, 10] fp16     ln(o/pc), ln(h/pc), ln(l/pc), ln(c/pc), z(ln amount), z(ln turnover_f), z(ln circ_mv),
                                          close at up limit, close at down limit, traded      (mach daily panels + base/)
<OUT>/mftg/intra.npy  [T, N, 48, 5] fp16  per 5-min bar: ln(open/pc), ln(high/pc), ln(low/pc), ln(close/pc), vol share of day
                                          (pc = previous close; missing bars carry the last close, vol share 0; no data = 0)
                                          This script fills the rows before INTRA15S_START from the lake's 1-minute bars (mach's 15s
                                          store starts on that day); mftg/build_intra15s.py fills the rest from mach.
Axes = <OUT>/shared/axes.npz (shared/build_base.py), so labels / universe / windows are shared.
usage: build_mftg.py [--daily_only]
"""
import sys
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from common import OUT, LAKE, INTRA15S_START, con, load_axes, SHARED
import machio

E = OUT / 'mftg'
B = SHARED / 'base'
HM = pd.date_range('2000-01-01 09:35', '2000-01-01 11:30', freq='5min').strftime('%H:%M').tolist() + \
     pd.date_range('2000-01-01 13:05', '2000-01-01 15:00', freq='5min').strftime('%H:%M').tolist()
assert len(HM) == 48
BAR = {h: i for i, h in enumerate(HM)}


def month_job(args):
    """One month of the lake's 1-minute bars (minute-end labels; 09:30 = opening auction, 15:00 = closing auction) -> 5-min bars,
    end-labelled: 09:35 takes 09:30..09:35, 13:05 takes 13:00..13:05, 15:00 takes 14:56..15:00; rows after 15:00 are dropped."""
    path, = args
    df = con().sql(f"""
        with m as (select ts_code, trade_time t, "open", high, low, "close", vol, date_trunc('day', trade_time) d
                   from read_parquet('{path}') where trade_time < '{INTRA15S_START}'),
        b as (select *, case when t <= d + interval 9 hour + interval 35 minute then d + interval 9 hour + interval 35 minute
                             when t > d + interval 11 hour + interval 30 minute and t <= d + interval 13 hour + interval 5 minute
                                  then d + interval 13 hour + interval 5 minute
                             else time_bucket(interval 5 minute, t - interval 1 second) + interval 5 minute end as bar
              from m where t <= d + interval 15 hour)
        select ts_code, bar as trade_time, arg_min(open, t) as "open", max(high) as high, min(low) as low, arg_max("close", t) as "close", sum(vol) as vol
        from b group by 1, 2""").df()
    return path, write_bars(df)


def write_bars(df):
    if df.empty: return 0
    d = pd.to_datetime(df.trade_time.dt.date)
    ti = pd.Index(DATES).get_indexer(d); ji = pd.Index(CODES).get_indexer(df.ts_code)
    bi = df.trade_time.dt.strftime('%H:%M').map(BAR).fillna(-1).astype(int).to_numpy()
    ok = (ti >= 0) & (ji >= 0) & (bi >= 0)
    df, ti, ji, bi = df[ok], ti[ok], ji[ok], bi[ok]
    if not len(df): return 0
    N = len(CODES)
    pc = PC[ti, ji]
    keys = np.unique(ti * N + ji); kpos = np.searchsorted(keys, ti * N + ji)
    X = np.full((len(keys), 48, 5), np.nan, np.float64)
    with np.errstate(all='ignore'):
        for c, name in enumerate(['open', 'high', 'low', 'close']):
            X[kpos, bi, c] = np.log(df[name].to_numpy() / pc)
        X[kpos, bi, 4] = df.vol.to_numpy()
    # carry the last close into missing bars (flat bar, zero volume); leading missing bars use 0 (= previous close)
    miss = np.isnan(X[:, :, 3])
    cl = pd.DataFrame(X[:, :, 3]).ffill(axis=1).fillna(0.0).to_numpy()
    for c in range(4): X[:, :, c] = np.where(miss, cl, X[:, :, c])
    v = np.nan_to_num(X[:, :, 4]); tot = v.sum(1, keepdims=True)
    X[:, :, 4] = np.where(tot > 0, v / np.maximum(tot, 1e-9), 0.0)
    X = np.nan_to_num(np.clip(X, -0.5, 1.0))
    mm = np.load(E / 'intra.npy', mmap_mode='r+')
    kt, kj = keys // N, keys % N
    for t in np.unique(kt):
        s = kt == t
        mm[t, kj[s]] = X[s].astype(np.float16)
    mm.flush(); del mm
    return len(keys)


def init(dates, codes, pc):
    global DATES, CODES, PC; DATES, CODES, PC = dates, codes, pc


if __name__ == '__main__':
    dates, codes = load_axes(); T, N = len(dates), len(codes)
    E.mkdir(parents=True, exist_ok=True)
    S = machio.Slicer(dates.strftime('%Y%m%d').astype(int).to_numpy(), list(codes))
    raw = {k: S.take(k).astype(np.float64) for k in ['open', 'high', 'low', 'close', 'pre_close']}
    pc = raw['pre_close']
    if '--daily_only' not in sys.argv:
        p = E / 'intra.npy'
        if p.exists() and np.load(p, mmap_mode='r').shape != (T, N, 48, 5): p.unlink()     # axes changed: start over
        if not p.exists(): np.lib.format.open_memmap(p, mode='w+', dtype=np.float16, shape=(T, N, 48, 5)).flush()
        early = np.flatnonzero(dates < pd.Timestamp(INTRA15S_START))
        mm = np.load(p, mmap_mode='r+'); mm[early] = 0; mm.flush(); del mm
        lo, hi = dates[0], dates[early[-1]]
        files = sorted(f for f in (LAKE / 'minute' / 'raw_1min').glob('year=*/month=*/data.parquet')
                       if lo.replace(day=1) <= pd.Timestamp(int(f.parts[-3][5:]), int(f.parts[-2][6:]), 1) <= hi)
        print('lake 1-min months', len(files), f'(rows before {INTRA15S_START})', flush=True)
        with mp.get_context('fork').Pool(6, initializer=init, initargs=(dates, codes, pc)) as pool:
            for path, n in pool.imap_unordered(month_job, [(str(f),) for f in files]):
                print(Path(path).parts[-3:-1], n, flush=True)
    # ---- daily raw panel
    traded = np.load(B / 'traded.npy')
    with np.errstate(all='ignore'):
        r = [np.log(raw[k] / pc) for k in ['open', 'high', 'low', 'close']]
        def csz(x):
            x = np.where(traded & np.isfinite(x), x, np.nan)
            return (x - np.nanmean(x, 1, keepdims=True)) / (np.nanstd(x, 1, keepdims=True) + 1e-9)
        amt = csz(np.log(np.load(B / 'amount.npy'))); tov = csz(np.log(np.load(B / 'ind_turnover_rate_f.npy'))); mv = csz(np.load(B / 'log_circ_mv.npy'))
        cr = np.load(B / 'close_raw.npy'); up = np.load(B / 'up_limit.npy'); dn = np.load(B / 'down_limit.npy')
        uph = (cr >= up - 0.005) & np.isfinite(up); dnh = (cr <= dn + 0.005) & np.isfinite(dn)
    D = np.stack([*[np.clip(x, -0.5, 1.0) for x in r], amt, tov, mv, uph, dnh, traded], -1).astype(np.float32)
    D[~traded] = 0.0
    D = np.nan_to_num(D).astype(np.float16)
    np.save(E / 'daily.npy', D)
    print('daily', D.shape, flush=True)
