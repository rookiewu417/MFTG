"""bars15s.aggregate against an independent reference: the clock-time mapping of the earlier 15s rebuild (build_mftg.bars_from_15s)
and of the earlier order-flow build (build_flow.py SQL), applied to synthetic 15-second rows."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # mftg/
import numpy as np
import pandas as pd
import pytest
from bars15s import NSLOT, SLOT_BAR, aggregate

D = pd.Timestamp('2025-03-12')


def slot_time(s):
    s = int(s)
    if s == 0: return D + pd.Timedelta('9h25min')
    if s <= 480: return D + pd.Timedelta('9h30min') + pd.Timedelta(seconds=15 * (s - 1))
    if s <= 948: return D + pd.Timedelta('13h') + pd.Timedelta(seconds=15 * (s - 481))
    return D + pd.Timedelta('15h')


HM = pd.date_range('2000-01-01 09:35', '2000-01-01 11:30', freq='5min').strftime('%H:%M').tolist() + \
     pd.date_range('2000-01-01 13:05', '2000-01-01 15:00', freq='5min').strftime('%H:%M').tolist()


def ref_bar(t):            # build_mftg.bars_from_15s (start-labelled 15s rows -> end-labelled 5-min bars)
    bar = t.floor('5min') + pd.Timedelta('5min')
    if t == D + pd.Timedelta('11h30min'): bar = t
    if bar <= D + pd.Timedelta('9h35min'): bar = D + pd.Timedelta('9h35min')
    if D + pd.Timedelta('11h30min') < bar <= D + pd.Timedelta('13h05min'): bar = D + pd.Timedelta('13h05min')
    if bar > D + pd.Timedelta('15h'): bar = D + pd.Timedelta('15h')
    return HM.index(bar.strftime('%H:%M'))


def ref_flow_bar(t):       # build_flow.py
    m = t.hour * 60 + t.minute
    return min(max((m - 570) // 5, 0), 23) if t.hour < 12 else 24 + min(max((m - 780) // 5, 0), 23)


def test_slot_to_bar_matches_both_clock_mappings():
    for s in range(NSLOT):
        t = slot_time(s)
        assert SLOT_BAR[s] == ref_bar(t) == ref_flow_bar(t), (s, t)


def synthetic(n=4, seed=0, p_valid=0.3):
    rng = np.random.default_rng(seed)
    va = rng.random((n, NSLOT)) < p_valid
    va[1] = False                                    # a stock without rows
    va[2, :200] = False                              # leading empty bars
    va[3, 300:600] = False                           # empty bars in the middle
    c = 1000 + np.cumsum(rng.integers(-3, 4, (n, NSLOT)), 1)
    o = c + rng.integers(-2, 3, (n, NSLOT)); h = np.maximum(o, c) + rng.integers(0, 3, (n, NSLOT)); l = np.minimum(o, c) - rng.integers(0, 3, (n, NSLOT))
    vol = rng.integers(1, 50, (n, NSLOT)) * 100; bvol = (vol * rng.random((n, NSLOT))).astype(np.int64)
    trans = rng.integers(1, 20, (n, NSLOT)); amt = vol * c
    pc = np.full(n, 1000.0)
    return va, o, h, l, c, vol, amt, trans, bvol, pc


def reference(va, o, h, l, c, vol, amt, trans, bvol, pc):
    n = va.shape[0]
    X = np.zeros((n, 48, 5)); F = np.zeros((n, 48, 2))
    for i in range(n):
        rows = [(ref_bar(slot_time(s)), s) for s in range(NSLOT) if va[i, s]]
        if not rows: continue
        df = pd.DataFrame(rows, columns=['bar', 's'])
        g = df.groupby('bar').s
        B = np.full((48, 5), np.nan)
        for b, ss in g:
            ss = ss.to_numpy()
            B[b] = [np.log(o[i, ss[0]] / pc[i]), np.log(h[i, ss].max() / pc[i]), np.log(l[i, ss].min() / pc[i]), np.log(c[i, ss[-1]] / pc[i]), vol[i, ss].sum()]
            v, bv, a, k = vol[i, ss].sum(), bvol[i, ss].sum(), amt[i, ss].sum(), trans[i, ss].sum()
            F[i, b, 0] = (bv - (v - bv)) / v
            F[i, b, 1] = (a / k)
        tot_a = sum(amt[i, s] for _, s in rows); tot_n = sum(trans[i, s] for _, s in rows)
        has = ~np.isnan(B[:, 3])
        F[i, has, 1] = np.clip(np.log(F[i, has, 1] / (tot_a / tot_n)), -5, 5)
        cl = pd.Series(B[:, 3]).ffill().fillna(0.0).to_numpy()
        for k in range(4): B[:, k] = np.where(np.isnan(B[:, 3]), cl, B[:, k])
        vv = np.nan_to_num(B[:, 4]); B[:, 4] = vv / vv.sum()
        X[i] = np.nan_to_num(np.clip(B, -0.5, 1.0))
    return X, F


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_aggregate_matches_reference(seed):
    args = synthetic(seed=seed)
    X, F = aggregate(*args)
    Xr, Fr = reference(*args)
    assert X.shape == (4, 48, 5) and F.shape == (4, 48, 2)
    assert np.allclose(X, Xr, atol=1e-6) and np.allclose(F, Fr, atol=1e-5)
    assert (X[1] == 0).all() and (F[1] == 0).all()                       # no rows -> zeros
    assert (X[2, :9, :4] == 0).all() and (X[2, :9, 4] == 0).all()       # leading empty bars: previous close, no volume


def test_empty_bars_carry_the_last_close():
    va, o, h, l, c, vol, amt, trans, bvol, pc = synthetic(seed=3)
    X, F = aggregate(va, o, h, l, c, vol, amt, trans, bvol, pc)
    empty = [b for b in range(48) if not va[3][SLOT_BAR == b].any()]
    assert empty
    for b in empty:
        prev = max(x for x in range(b) if va[3][SLOT_BAR == x].any())
        assert np.allclose(X[3, b, :4], X[3, prev, 3]) and X[3, b, 4] == 0 and (F[3, b] == 0).all()
