"""End-to-end track: extra order-flow channels from the 15-second bars (2020+), aggregated to the 48 five-minute bars
(read next to flow.npy with train_mftg.py --flow 2).

build/mftg/flow_x.npy [T, N, 48, 3] fp16:
  0: active trade-count imbalance (buy_count - sale_count) / (buy_count + sale_count) in the bar (0 if no trades)
  1: ln(average active-buy trade amount / average active-sell trade amount), clipped to +-5 (0 if either side has no trades)
  2: realised volatility of the 15s close-to-close log returns ending in the bar, in percent, clipped to [0, 10]
The 09:25 call auction is folded into the first bar and the 15:00 closing auction into the last (as in build_flow.py);
the first 15s bar of the day has no return. Days before 2020 = 0.
"""
import sys
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from common import OUT, LAKE, con, load_axes

E = OUT / 'mftg'
dates, codes = load_axes(); T, N = len(dates), len(codes)
CPOS = pd.Index(codes)


def job(args):
    t, path = args
    df = con().sql(f"""
        with s as (
          select ts_code,
                 case when hour(trade_time) < 12 then least(greatest((hour(trade_time) * 60 + minute(trade_time) - 570) // 5, 0), 23)
                      else 24 + least(greatest((hour(trade_time) * 60 + minute(trade_time) - 780) // 5, 0), 23) end as bar,
                 buy_amount, sale_amount, buy_count, sale_count,
                 ln(close / lag(close) over (partition by ts_code order by trade_time)) as r
          from read_parquet('{path}') where close > 0)
        select ts_code, bar, sum(buy_amount) ba, sum(sale_amount) sa, sum(buy_count) bc, sum(sale_count) sc,
               sqrt(sum(r * r)) rv
        from s group by 1, 2""").df()
    j = CPOS.get_indexer(df.ts_code); ok = j >= 0; df = df[ok]; j = j[ok]; b = df.bar.to_numpy()
    X = np.zeros((N, 48, 3), np.float32)
    with np.errstate(all='ignore'):
        bc, sc = df.bc.to_numpy(np.float64), df.sc.to_numpy(np.float64)
        X[j, b, 0] = np.where(bc + sc > 0, (bc - sc) / (bc + sc), 0.0)
        rel = np.log((df.ba.to_numpy() / bc) / (df.sa.to_numpy() / sc))
        X[j, b, 1] = np.where((bc > 0) & (sc > 0) & np.isfinite(rel), np.clip(rel, -5, 5), 0.0)
        rv = df.rv.to_numpy(np.float64) * 100
        X[j, b, 2] = np.where(np.isfinite(rv), np.clip(rv, 0, 10), 0.0)
    mm = np.load(E / 'flow_x.npy', mmap_mode='r+'); mm[t] = X.astype(np.float16); mm.flush(); del mm
    return t, len(df)


if __name__ == '__main__':
    np.lib.format.open_memmap(E / 'flow_x.npy', mode='w+', dtype=np.float16, shape=(T, N, 48, 3))
    tpos = {d.strftime('%Y-%m-%d'): i for i, d in enumerate(dates)}
    jobs = []
    for p in sorted((LAKE / 'flow_bars' / '15s').glob('date=*')):
        d = p.name[5:]
        if d in tpos: jobs.append((tpos[d], str(p / 'data.parquet')))
    print('days', len(jobs), flush=True)
    n = 0
    with mp.get_context('fork').Pool(8) as pool:
        for t, k in pool.imap_unordered(job, jobs):
            n += 1
            if n % 100 == 0: print(n, dates[t].date(), k, flush=True)
    print('done')
