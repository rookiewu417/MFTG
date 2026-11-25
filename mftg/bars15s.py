"""mach 15-second grid -> the 48 five-minute bars of the end-to-end inputs (numpy only).

mach's 15s store keeps one row of 950 slots per stock and day: slot 0 = 09:25 call auction, 1..480 = 09:30:00..11:29:45,
481..948 = 13:00:00..14:56:45, 949 = 15:00 closing auction (mach/python/mach/dsl.py _bin_of). The 48 bars are
09:35..11:30 and 13:05..15:00, end-labelled; the opening auction joins the first bar and the closing auction the last
(the same bars the lake's 5-minute files and the earlier 15s rebuild used).
"""
import numpy as np

NSLOT = 950
SLOT_BAR = np.empty(NSLOT, np.int64)
SLOT_BAR[0] = 0
SLOT_BAR[1:481] = (np.arange(1, 481) - 1) // 20
SLOT_BAR[481:949] = 24 + (np.arange(481, 949) - 481) // 20
SLOT_BAR[949] = 47
STARTS = np.flatnonzero(np.r_[True, np.diff(SLOT_BAR) != 0])          # first slot of each of the 48 bars
assert len(STARTS) == 48


def aggregate(valid, o, h, l, c, vol, amt, trans, bvol, pc):
    """Per stock and bar. Inputs [n, 950] (valid: slot has a row; prices in the unit of pc) and pc [n] = previous close.
    Returns intra [n, 48, 5] float32: ln(open/pc), ln(high/pc), ln(low/pc), ln(close/pc), volume share of the day
             (bars without trades carry the last close with share 0; leading empty bars = 0; no rows at all = 0), clipped to [-0.5, 1]
         flow  [n, 48, 2] float32: (buy_vol - sell_vol) / vol in the bar (0 without volume),
             ln(average trade size in the bar / average trade size of the day) clipped to [-5, 5] (0 without trades)."""
    va = np.asarray(valid).astype(bool)
    f = lambda x: np.asarray(x, np.float64)
    n = va.shape[0]
    idx = np.arange(NSLOT)
    first = np.minimum.reduceat(np.where(va, idx, 10 ** 6), STARTS, axis=1)
    last = np.maximum.reduceat(np.where(va, idx, -1), STARTS, axis=1)
    has = last >= 0
    rows = np.arange(n)[:, None]
    O = np.where(has, f(o)[rows, np.minimum(first, NSLOT - 1)], np.nan)
    C = np.where(has, f(c)[rows, np.maximum(last, 0)], np.nan)
    Hh = np.where(has, np.maximum.reduceat(np.where(va, f(h), -np.inf), STARTS, axis=1), np.nan)
    Ll = np.where(has, np.minimum.reduceat(np.where(va, f(l), np.inf), STARTS, axis=1), np.nan)
    s = lambda x: np.add.reduceat(np.where(va, f(x), 0.0), STARTS, axis=1)
    V, A, NT, BV = s(vol), s(amt), s(trans), s(bvol)
    pc = f(pc)[:, None]
    X = np.full((n, 48, 5), np.nan)
    with np.errstate(all='ignore'):
        for k, p in enumerate([O, Hh, Ll, C]): X[:, :, k] = np.log(p / pc)
    miss = np.isnan(X[:, :, 3])
    cl = X[:, :, 3].copy()
    for b in range(1, 48): cl[:, b] = np.where(np.isnan(cl[:, b]), cl[:, b - 1], cl[:, b])
    cl = np.nan_to_num(cl)
    for k in range(4): X[:, :, k] = np.where(miss, cl, X[:, :, k])
    tot = V.sum(1, keepdims=True)
    X[:, :, 4] = np.where(tot > 0, V / np.maximum(tot, 1e-9), 0.0)
    X = np.nan_to_num(np.clip(X, -0.5, 1.0))
    X[~has.any(1)] = 0.0
    F = np.zeros((n, 48, 2))
    with np.errstate(all='ignore'):
        F[:, :, 0] = np.where(V > 0, (2 * BV - V) / V, 0.0)
        rel = np.log((A / NT) / (A.sum(1, keepdims=True) / NT.sum(1, keepdims=True)))
        F[:, :, 1] = np.where(np.isfinite(rel) & (NT > 0), np.clip(rel, -5, 5), 0.0)
    return X.astype(np.float32), F.astype(np.float32)
