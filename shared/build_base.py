"""Build the daily panels from the mach store: axes, universe/tradability masks, labels, and eval aux fields.

Everything is point-in-time at the close of feature date t; labels start at the next open (t+1).
Outputs: <OUT>/shared/axes.npz and <OUT>/shared/base/*.npy.

Sources: mach daily panels (prices, adjustment factor, limits, indicator fields, ST flag, listing age, SW-1 industry) via
shared/machio.py; CSI300 / CSI500 / CSI1000 constituents from the data lake (index/weight), which mach does not hold.
  axes     dates = mach calendar days in [CAL_START, CAL_END]; codes = non-BJ codes with a price in the window, ordered as
           described at AXIS_BASE_END in common.py
  traded   close and open finite and > 0, vol > 0
  univ     traded, not ST / delisting (mach 'st': name history contains ST or 退), >= 120 trading days since listing
           (listing day from mach 'list_cdays'); empty on the first UNIV_WARMUP days of the panel
  y<h>     open(t+1) -> open(t+1+h) on adjusted opens, NaN unless buyable at the t+1 open (traded, not opening at the up limit);
           h = 1, 2, 3, 5, 10, 20.  y10cc = close(t) -> close(t+10) (the baseline's label, comparison only)
  industry mach industry_l1 (SW-1 as of each day, no back-fill; -1 = none); meta.json ind_codes = the matching index codes
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LAKE, MACH, CAL_START, CAL_END, AXIS_BASE_END, UNIV_WARMUP, con, SHARED
import machio

t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.0f}s]', *a, flush=True)

LABELS = (1, 2, 3, 5, 10, 20)


def order_codes(codes, first_day, base_end):
    """Code axis: codes first traded on or before base_end sorted by code, then later codes by (first trading day, code).
    first_day: YYYYMMDD of each code's first trading day in the window."""
    codes, first_day = np.asarray(codes, dtype=object), np.asarray(first_day)
    old = first_day <= base_end
    later = np.flatnonzero(~old)
    later = later[np.lexsort((codes[later], first_day[later]))]
    return np.concatenate([np.sort(codes[old]), codes[later]]).astype(object)


def shift(a, k):
    out = np.full_like(a, np.nan if a.dtype.kind == 'f' else False)
    if k > 0: out[:-k] = a[k:]
    return out


def main():
    B = SHARED / 'base'; B.mkdir(parents=True, exist_ok=True)
    ymd = lambda s: int(s.replace('-', ''))

    # ---------- axes ----------
    cal = machio.calendar()
    assert cal[-1] >= ymd(CAL_END), f'mach calendar ends {cal[-1]}, before CAL_END {CAL_END}'
    dint = cal[(cal >= ymd(CAL_START)) & (cal <= ymd(CAL_END))]
    mcodes = machio.codes()
    cand = [c for c in mcodes if not c.endswith('.BJ')]
    close_all = machio.Slicer(dint, cand).take('close')
    seen = np.isfinite(close_all).any(0)
    first = np.where(seen, dint[np.argmax(np.isfinite(close_all), 0)], 0)
    codes = order_codes(np.array(cand, dtype=object)[seen], first[seen], ymd(AXIS_BASE_END))
    del close_all
    dates = pd.to_datetime(dint.astype(str), format='%Y%m%d')
    T, N = len(dates), len(codes)
    np.savez(SHARED / 'axes.npz', dates=dates.to_numpy(), codes=codes)
    log('axes', T, N, dates[0].date(), dates[-1].date(), 'codes after', AXIS_BASE_END, int((first[seen] > ymd(AXIS_BASE_END)).sum()))

    S = machio.Slicer(dint, list(codes))
    P = {k: S.take(k) for k in ['open', 'close', 'vol', 'amount', 'adj_factor', 'up_limit', 'down_limit', 'turnover_rate_f', 'circ_mv']}
    log('mach daily panels loaded')

    traded = np.isfinite(P['close']) & (np.nan_to_num(P['vol']) > 0) & np.isfinite(P['open']) & (np.nan_to_num(P['open']) > 0)
    adj = pd.DataFrame(P['adj_factor']).ffill().bfill().to_numpy(np.float32)   # adj factor only changes on ex-dates
    aopen = np.where(traded, P['open'] * adj, np.nan)
    aclose = np.where(traded, P['close'] * adj, np.nan)

    # ---------- universe ----------
    lc = S.take('list_cdays', full_history=True)                  # [T_mach, N] calendar days since listing, -1 before / unknown
    listed = lc >= 0
    list_row = np.where(listed.any(0), np.argmax(listed, 0), np.iinfo(np.int32).max // 2)   # first trading day on/after listing
    age = (S.r0 + np.arange(T))[:, None] - list_row[None, :]      # trading days since listing (negative before listing)
    st_m = machio.meta('st')
    st = S.take('st') == 1
    univ = traded & ~st & (age >= 120)
    univ[:UNIV_WARMUP] = False                                    # warm-up rows of the panel carry no samples (common.UNIV_WARMUP)
    log('universe mean size', int(univ.sum(1).mean()), 'st share', round(float(st.mean()), 4), '(st missing value', st_m['missing'], ')')

    # ---------- entry feasibility and labels ----------
    up_hit_open = np.nan_to_num(P['open']) >= np.nan_to_num(P['up_limit'], nan=np.inf) - 0.005
    buyable = shift(traded & ~up_hit_open, 1).astype(bool)     # can buy at the t+1 open
    for h in LABELS:
        r = shift(aopen, 1 + h) / shift(aopen, 1) - 1          # open(t+1) -> open(t+1+h)
        np.save(B / f'y{h}.npy', np.where(buyable, r, np.nan).astype(np.float32))
    y10cc = (shift(aclose, 10) / aclose - 1).astype(np.float32)
    log('labels', LABELS)

    # ---------- aux: industry, size, index membership ----------
    im = machio.meta('industry_l1')
    ind = S.take('industry_l1').astype(np.int16)
    ind[ind == im['missing']] = -1
    ind_codes = [im['labels'][str(k)].split()[0] for k in range(len(im['labels']))]
    log('industry coverage on univ', round(float((ind[univ] >= 0).mean()), 4), 'n_ind', len(ind_codes))

    w = con().sql(f"""select trade_date, index_code, ts_code from read_parquet('{LAKE}/index/weight/*/*.parquet', hive_partitioning=false)
                      where index_code in ('000300.SH','000905.SH','000852.SH') and trade_date >= '2018-01-01'""").df()
    w['trade_date'] = pd.to_datetime(w.trade_date)
    bit = {'000300.SH': 1, '000905.SH': 2, '000852.SH': 4}
    cidx = pd.Index(codes)
    idx_mem = np.zeros((T, N), np.uint8)
    for code, wi in w.groupby('index_code'):   # each index's snapshot applies from the next trading day until its own next snapshot
        snaps = sorted(wi.trade_date.unique())
        for i, s in enumerate(snaps):
            a = dates.searchsorted(s, side='right')
            b = dates.searchsorted(snaps[i + 1], side='right') if i + 1 < len(snaps) else T
            j = cidx.get_indexer(wi.ts_code[wi.trade_date == s]); j = j[j >= 0]
            idx_mem[a:b, j] |= bit[code]
    log('index membership sizes (last day)', [int(((idx_mem[-1] & b_) > 0).sum()) for b_ in (1, 2, 4)], 'last snapshot', str(w.trade_date.max().date()))

    np.save(B / 'univ.npy', univ); np.save(B / 'buyable.npy', buyable); np.save(B / 'traded.npy', traded)
    np.save(B / 'y10cc.npy', y10cc); np.save(B / 'industry.npy', ind); np.save(B / 'index_member.npy', idx_mem)
    with np.errstate(divide='ignore', invalid='ignore'):
        np.save(B / 'log_circ_mv.npy', np.log(P['circ_mv']).astype(np.float32))
    np.save(B / 'aopen.npy', aopen.astype(np.float32)); np.save(B / 'aclose.npy', aclose.astype(np.float32))
    np.save(B / 'up_limit.npy', P['up_limit']); np.save(B / 'down_limit.npy', P['down_limit'])
    np.save(B / 'close_raw.npy', P['close']); np.save(B / 'amount.npy', P['amount'])
    np.save(B / 'ind_turnover_rate_f.npy', P['turnover_rate_f'])
    (B / 'meta.json').write_text(json.dumps({
        'T': T, 'N': N, 'source': f'mach store {MACH} (calendar end {cal[-1]}); index weights from {LAKE}/index/weight',
        'ind_codes': ind_codes, 'index_bits': bit,
        'labels': {f'y{h}': f'open(t+1)->open(t+{1 + h}), NaN unless buyable at t+1 open' for h in LABELS} |
                  {'y10cc': 'close(t)->close(t+10), baseline label'}}, ensure_ascii=False, indent=1))
    log('done')


if __name__ == '__main__':
    main()
