"""Read-only access to the mach store (~/projects/data/mach, built by ~/projects/mach).

Layout (see mach/python/mach/axes.py and panel.py):
  axes/calendar.i32         trading days YYYYMMDD (int32, ascending)
  axes/codes.txt            stock codes, one per line; append-only (a code's column never moves); N_pad = N rounded up to 64
  daily/<name>.json         panel description: dtype (float32 | int16 | uint8), T, N_pad, missing value of integer panels, labels
  daily/<name>.<f32|i16|u8> [T][N_pad] row-major, one row per calendar day
Only numpy is needed, so this works in MFTG's environment; the 15s store needs mach's compiled core (mftg/build_intra15s.py).
"""
import json
import numpy as np
from common import MACH

SUFFIX = {'float32': 'f32', 'int16': 'i16', 'uint8': 'u8'}


def calendar(root=MACH):
    return np.fromfile(root / 'axes' / 'calendar.i32', dtype=np.int32)


def codes(root=MACH):
    return [c for c in (root / 'axes' / 'codes.txt').read_text().splitlines() if c]


def meta(name, root=MACH):
    return json.loads((root / 'daily' / f'{name}.json').read_text())


def panel(name, root=MACH):
    """Read-only memmap [T, N_pad] on the full mach calendar."""
    m = meta(name, root)
    return np.memmap(root / 'daily' / f"{name}.{SUFFIX[m['dtype']]}", dtype=np.dtype(m['dtype']), mode='r', shape=(m['T'], m['N_pad']))


class Slicer:
    """Cut mach panels down to a (dates, codes) panel. dates: YYYYMMDD ints, a contiguous run of the mach calendar."""

    def __init__(self, dates_ymd, code_list, root=MACH):
        self.root = root
        cal = calendar(root)
        rows = np.searchsorted(cal, dates_ymd)
        assert (rows < len(cal)).all() and (cal[np.minimum(rows, len(cal) - 1)] == dates_ymd).all(), 'dates not on the mach calendar'
        assert (np.diff(rows) == 1).all(), 'dates must be a contiguous run of the mach calendar'
        self.r0, self.r1 = int(rows[0]), int(rows[-1]) + 1
        pos = {c: j for j, c in enumerate(codes(root))}
        missing = [c for c in code_list if c not in pos]
        assert not missing, f'codes missing from the mach axis: {missing[:5]}'
        self.cols = np.array([pos[c] for c in code_list])

    def take(self, name, full_history=False):
        """[T, N] array (float panels keep NaN; integer panels keep their raw values, see meta(name)['missing'])."""
        p = panel(name, self.root)
        assert p.shape[0] >= self.r1, f'{name} ends before the requested dates'
        rows = p if full_history else p[self.r0:self.r1]
        return np.asarray(rows[:, self.cols])
