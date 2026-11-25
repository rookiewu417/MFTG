"""machio reads the mach store layout; build_base.order_codes keeps old code positions when the axis grows."""
import json, sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import machio
from build_base import order_codes


def fake_store(root, T=8, codes=('000001.SZ', '000002.SZ', '600000.SH')):
    (root / 'axes').mkdir(parents=True); (root / 'daily').mkdir()
    cal = np.array([20250102, 20250103, 20250106, 20250107, 20250108, 20250109, 20250110, 20250113][:T], np.int32)
    cal.tofile(root / 'axes' / 'calendar.i32')
    (root / 'axes' / 'codes.txt').write_text('\n'.join(codes) + '\n')
    npad = 64
    x = np.arange(T * npad, dtype=np.float32).reshape(T, npad)
    x.tofile(root / 'daily' / 'close.f32')
    (root / 'daily' / 'close.json').write_text(json.dumps({'name': 'close', 'dtype': 'float32', 'T': T, 'N_pad': npad, 'missing': None}))
    g = np.full((T, npad), -1, np.int16); g[:, 1] = 7
    g.tofile(root / 'daily' / 'industry_l1.i16')
    (root / 'daily' / 'industry_l1.json').write_text(json.dumps({'name': 'industry_l1', 'dtype': 'int16', 'T': T, 'N_pad': npad, 'missing': -1}))
    return cal, x, g


def test_slicer_takes_rows_and_columns(tmp_path):
    cal, x, g = fake_store(tmp_path)
    s = machio.Slicer(cal[2:6], ['600000.SH', '000001.SZ'], root=tmp_path)
    assert np.array_equal(s.take('close'), x[2:6][:, [2, 0]])
    assert np.array_equal(s.take('industry_l1'), g[2:6][:, [2, 0]])
    assert s.take('close', full_history=True).shape == (8, 2)
    assert machio.meta('industry_l1', tmp_path)['missing'] == -1


def test_slicer_rejects_gaps_and_unknown_codes(tmp_path):
    cal, _, _ = fake_store(tmp_path)
    with pytest.raises(AssertionError): machio.Slicer(cal[[0, 2]], ['000001.SZ'], root=tmp_path)
    with pytest.raises(AssertionError): machio.Slicer(np.array([20250104]), ['000001.SZ'], root=tmp_path)
    with pytest.raises(AssertionError): machio.Slicer(cal[:3], ['000003.SZ'], root=tmp_path)


def test_order_codes_appends_later_listings():
    codes = ['600001.SH', '000002.SZ', '301999.SZ', '000001.SZ', '688999.SH', '001300.SZ']
    first = [20200102, 20180702, 20261020, 20190101, 20261020, 20260915]
    out = order_codes(codes, first, 20260910)
    assert list(out) == ['000001.SZ', '000002.SZ', '600001.SH', '001300.SZ', '301999.SZ', '688999.SH']
    # extending the window again keeps every earlier position
    out2 = order_codes(codes + ['000999.SZ'], first + [20261103], 20260910)
    assert list(out2[:len(out)]) == list(out) and out2[-1] == '000999.SZ'
