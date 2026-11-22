"""End-to-end track: order-book channels from the 3-second 5-level snapshots (orderbook, 2024+), aggregated to the 48 five-minute
bars (read with train_mftg.py --lob 1). Runs next to the snapshots: ORDERBOOK = snapshot dir.

build/mftg/lob.npy [T, N, 48, 4] fp16, time averages over the continuous-auction snapshots (09:30-14:57) of each bar:
  0: level-1 queue imbalance (bidv1 - askv1) / (bidv1 + askv1)   (+1 / -1 when one side is empty, e.g. at a price limit)
  1: 5-level depth imbalance (sum bidv - sum askv) / (sum bidv + sum askv)
  2: relative spread (askp1 - bidp1) / mid in bp / 10, clipped to [0, 20] (snapshots with both sides quoted only)
  3: ln(5-level quoted notional / the stock's mean over the day), clipped to +-3
Bars without snapshots and days before 2024 = 0 (the model gets a has-order-book flag).
"""
import os, sys
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from common import OUT, con, load_axes

E = OUT / 'mftg'
ORDERBOOK = Path(os.environ.get('ORDERBOOK', '/data/DB/stock_a/orderbook'))
dates, codes = load_axes(); T, N = len(dates), len(codes)
CPOS = pd.Index(codes)
BV = ' + '.join(f'bidv{k}' for k in range(1, 6)); AV = ' + '.join(f'askv{k}' for k in range(1, 6))
NOT = ' + '.join(f'bidp{k} * bidv{k} + askp{k} * askv{k}' for k in range(1, 6))


def job(args):
    t, path = args
    df = con().sql(f"""
        with r as (select *, cast("time" as time) tm from read_parquet('{path}')),
        s as (
          select symbol,
                 case when hour(tm) < 12 then (hour(tm) * 60 + minute(tm) - 570) // 5
                      else 24 + (hour(tm) * 60 + minute(tm) - 780) // 5 end as bar,
                 case when bidv1 + askv1 > 0 then (bidv1 - askv1) / (bidv1 + askv1) end as qi1,
                 case when {BV} + {AV} > 0 then (({BV}) - ({AV})) / (({BV}) + ({AV})) end as qi5,
                 case when bidp1 > 0 and askp1 > bidp1 then (askp1 - bidp1) / ((askp1 + bidp1) / 2) * 1000 end as spr,
                 {NOT} as notional
          from r
          where tm >= time '09:30:00' and tm < time '14:57:00' and not (tm >= time '11:30:00' and tm < time '13:00:00'))
        select symbol, bar, avg(qi1) qi1, avg(qi5) qi5, avg(spr) spr, avg(notional) dep
        from s where bar between 0 and 47 group by 1, 2""").df()
    j = CPOS.get_indexer(df.symbol); ok = j >= 0; df = df[ok]; j = j[ok]; b = df.bar.to_numpy()
    X = np.zeros((N, 48, 4), np.float32)
    with np.errstate(all='ignore'):
        X[j, b, 0] = np.nan_to_num(df.qi1.to_numpy(np.float64))
        X[j, b, 1] = np.nan_to_num(df.qi5.to_numpy(np.float64))
        X[j, b, 2] = np.clip(np.nan_to_num(df.spr.to_numpy(np.float64)), 0, 20)
        dep = df.dep.to_numpy(np.float64); day = df.assign(j=j).groupby('j').dep.transform('mean').to_numpy()
        rel = np.log(dep / day)
        X[j, b, 3] = np.where(np.isfinite(rel), np.clip(rel, -3, 3), 0.0)
    mm = np.load(E / 'lob.npy', mmap_mode='r+'); mm[t] = X.astype(np.float16); mm.flush(); del mm
    return t, len(df)


if __name__ == '__main__':
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    np.lib.format.open_memmap(E / 'lob.npy', mode='w+', dtype=np.float16, shape=(T, N, 48, 4))
    tpos = {d.strftime('%Y-%m-%d'): i for i, d in enumerate(dates)}
    jobs = [(tpos[p.stem], str(p)) for p in sorted(ORDERBOOK.glob('*.parquet')) if p.stem in tpos]
    print('days', len(jobs), flush=True)
    n = 0
    with mp.get_context('fork').Pool(procs) as pool:
        for t, k in pool.imap_unordered(job, jobs):
            n += 1
            if n % 50 == 0: print(n, dates[t].date(), k, flush=True)
    print('done')
