"""--intra_center, --half_life, multi-label, --flow 2 / --intra_demean / --demean 2 runs: unit checks plus a tiny end-to-end CPU run on synthetic data."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # mftg/
import json, subprocess
import numpy as np
import pandas as pd
import pytest
import torch
import train_mftg
from train_mftg import MFTG, IntraEnc, epoch_days


@pytest.mark.parametrize('center', [1, 2])
def test_centering_removes_the_day_offset(center):
    torch.manual_seed(0)
    enc = IntraEnc(d=16, layers=1, cin=5, center=center).eval()
    x = torch.randn(7, 48, 5) * 0.01; x[..., 4] = torch.rand(7, 48) / 48
    shifted = x.clone(); shifted[..., :4] += torch.randn(7, 1, 1) * 0.05      # same intraday shape, different day level
    with torch.no_grad():
        assert torch.allclose(enc(x), enc(shifted), atol=1e-5)
        assert not torch.allclose(IntraEnc(16, 1, cin=5, center=0).eval()(x), IntraEnc(16, 1, cin=5, center=0).eval()(shifted), atol=1e-3)


def test_epoch_days_uniform_is_a_permutation():
    days = np.arange(100, 400, 2)
    out = epoch_days(days, np.random.default_rng(0), 0)
    assert sorted(out) == sorted(days)


def test_epoch_days_recency_weights():
    days = np.arange(0, 1000)
    out = epoch_days(days, np.random.default_rng(0), 100)
    assert len(out) == len(days) and set(out) <= set(days)
    # with a 100-day half-life the newest 100 days carry ~half of the weight
    assert 0.45 < np.mean(out >= 900) < 0.55


def _synthetic(root, T=700, N=120):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range('2022-01-03', periods=T)
    codes = np.array([f'{i:06d}.SZ' for i in range(N)], dtype=object)
    root.mkdir()
    np.savez(root / 'axes.npz', dates=dates.to_numpy(), codes=codes)
    np.save(root / 'univ.npy', np.ones((T, N), bool))
    for k in ('y5', 'y10', 'y20'): np.save(root / f'{k}.npy', rng.normal(size=(T, N)).astype(np.float32))
    np.save(root / 'industry.npy', rng.integers(0, 5, (T, N)).astype(np.int16))
    np.save(root / 'log_circ_mv.npy', rng.normal(size=(T, N)).astype(np.float32))
    np.save(root / 'daily.npy', (rng.normal(size=(T, N, 10)) * 0.01).astype(np.float16))
    it = (rng.normal(size=(T, N, 48, 5)) * 0.01).astype(np.float16); it[..., 4] = 1 / 48
    np.save(root / 'intra.npy', it)
    np.save(root / 'market.npy', rng.normal(size=(T, 10)).astype(np.float32))
    np.save(root / 'extra.npy', rng.normal(size=(T, N, 6)).astype(np.float16))
    np.save(root / 'flow.npy', rng.normal(size=(T, N, 48, 2)).astype(np.float16))
    np.save(root / 'flow_x.npy', rng.normal(size=(T, N, 48, 3)).astype(np.float16))
    lob = rng.normal(size=(T, N, 48, 4)).astype(np.float16); lob[:T // 2] = 0; np.save(root / 'lob.npy', lob)   # order book only later
    np.save(root / 'sty14.npy', rng.normal(size=(T, N, 14)).astype(np.float32))                                 # style design (drawn last: the arrays above keep their values)


OPTION_SETS = [
    ['--label', 'y5+y10+y20', '--intra_center', '1', '--half_life', '120'],
    ['--mkt', '1', '--head', 'glu'],
    ['--mkt', '2', '--rnn', 'lstm', '--no_intra', '1'],
    ['--extra', '1'],
    ['--extra', '1', '--mkt', '2', '--no_intra', '1'],
    ['--extra', '1', '--xmode', '1', '--xdrop', '0.2', '--no_intra', '1'],
    ['--extra', '1', '--xmode', '1', '--extra_cpu', '1', '--no_intra', '1'],
    ['--extra', '1', '--xmode', '1', '--xlr', '0.2', '--xh', '16', '--demean', '1', '--vol_label', '20', '--no_intra', '1'],
    ['--extra', '1', '--xdrop', '0.2', '--demean', '1'],
    ['--extra', '1', '--xmode', '1', '--flow', '1', '--vol_label', '20'],                  # intraday member + factor branch
    ['--extra', '1', '--xmode', '1', '--flow', '1', '--extra_cpu', '1', '--xdrop', '0.3'],
    ['--flow', '1', '--intra_demean', '1', '--demean', '1'],
    ['--flow', '2', '--intra_demean', '1', '--demean', '2', '--vol_label', '20'],
    ['--flow', '1', '--lob', '1'],
    ['--lob', '1'],
    ['--no_intra', '1', '--demean', '1', '--vol_label', '20', '--vol_dm', '1'],
    ['--no_intra', '1', '--demean', '1', '--vol_label', '20', '--vol_scale', '20'],
    ['--vol_scale', '20', '--extra', '1', '--xdrop', '0.2', '--mkt', '2'],
    ['--no_intra', '1', '--neutral', '3', '--proj', '1', '--hinge', '0.7', '--val_metric', 'hinge'],                 # style-free right-tail objective
    ['--no_intra', '1', '--neutral', '3', '--proj', '1', '--hinge', '0.7', '--val_metric', 'hinge', '--extra', '1', '--xmode', '2', '--xr', '4'],
    ['--no_intra', '1', '--val_log', '1', '--extra', '1', '--xmode', '1'],
]


@pytest.mark.parametrize('opts', OPTION_SETS, ids=lambda o: ' '.join(o))
def test_tiny_run_with_new_options(tmp_path, opts):
    data = tmp_path / 'e2e'; _synthetic(data)
    cmd = [sys.executable, str(Path(train_mftg.__file__)), '--data', str(data), '--out', str(tmp_path / 'out'), '--name', 'tiny',
           '--blocks', '2024H2', '--seeds', '7', '--neutral', '1', '--refit', '1', '--epochs', '2',
           '--patience', '1', '--lookback', '20', '--days_intra', '3', '--d', '8', '--hidden', '8', '--layers', '1',
           '--stride', '10', '--device', 'cpu', '--amp', '0'] + opts
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    z = np.load(tmp_path / 'out' / 'tiny' / '2024H2_pred.npz')
    assert np.isfinite(z['pred']).all() and z['feature_date'].min() >= 20240701 and z['feature_date'].max() <= 20241231
    a = json.loads((tmp_path / 'out' / 'tiny' / 'args.json').read_text())
    for k, v in zip(opts[::2], opts[1::2]):
        got = a[k[2:]]; assert (float(got) == float(v)) if isinstance(got, (int, float)) else got == v


@pytest.mark.parametrize('opts', [['--flow', '1', '--vol_label', '20'], ['--no_intra', '1', '--demean', '1', '--vol_label', '20', '--vol_dm', '1', '--vol_scale', '20']],
                         ids=lambda o: ' '.join(o))
def test_saved_model_reproduces_the_predictions(tmp_path, opts):
    data = tmp_path / 'e2e'; _synthetic(data)
    base = [sys.executable, str(Path(train_mftg.__file__)), '--data', str(data), '--out', str(tmp_path / 'out'), '--blocks', '2024H2',
            '--seeds', '7,11', '--neutral', '1', '--refit', '1', '--epochs', '2', '--patience', '1', '--lookback', '20', '--days_intra', '3',
            '--d', '8', '--hidden', '8', '--layers', '1', '--stride', '10', '--device', 'cpu', '--amp', '0'] + opts
    r = subprocess.run(base + ['--name', 'fit', '--save_model', '1'], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / 'out' / 'fit' / '2024H2_s7.pt').exists() and (tmp_path / 'out' / 'fit' / '2024H2_s11.pt').exists()
    r = subprocess.run(base + ['--name', 'again', '--load_model', str(tmp_path / 'out' / 'fit')], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    a, b = np.load(tmp_path / 'out' / 'fit' / '2024H2_pred.npz'), np.load(tmp_path / 'out' / 'again' / '2024H2_pred.npz')
    assert np.array_equal(a['stock'], b['stock']) and np.allclose(a['seed_preds'], b['seed_preds'], atol=1e-6)
    log = json.loads((tmp_path / 'out' / 'again' / '2024H2_log.json').read_text())
    assert all('loaded_from' in x and 'best_epoch' in x for x in log)


def test_load_block_predicts_another_window_with_saved_weights(tmp_path):
    data = tmp_path / 'e2e'; _synthetic(data)
    base = [sys.executable, str(Path(train_mftg.__file__)), '--data', str(data), '--out', str(tmp_path / 'out'), '--seeds', '7', '--neutral', '1', '--refit', '1',
            '--epochs', '2', '--patience', '1', '--lookback', '20', '--d', '8', '--hidden', '8', '--layers', '1', '--stride', '10', '--device', 'cpu', '--amp', '0', '--no_intra', '1']
    r = subprocess.run(base + ['--name', 'fit', '--blocks', '2024H1', '--save_model', '1'], capture_output=True, text=True, timeout=600); assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run(base + ['--name', 'fwd', '--blocks', '2024H2', '--load_model', str(tmp_path / 'out' / 'fit'), '--load_block', '2024H1'], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    z = np.load(tmp_path / 'out' / 'fwd' / '2024H2_pred.npz'); log = json.loads((tmp_path / 'out' / 'fwd' / '2024H2_log.json').read_text())
    assert np.isfinite(z['pred']).all() and z['feature_date'].min() >= 20240701 and log[0]['loaded_from'].endswith('2024H1_s7.pt')


def _cpu_data(tmp_path, neutral=0):
    data = tmp_path / 'e2e'; _synthetic(data, T=120, N=150)
    return train_mftg.Data(str(data), 'y10', neutral, torch.device('cpu'), 20, 3, intra=False)


def test_vol_dm_label_is_the_market_relative_return_over_volatility(tmp_path):
    from scipy.stats import norm, rankdata
    D = _cpu_data(tmp_path); D.vol_label = 20; t = 100
    D.ys = [D.ys[0].astype(np.float64)]; D.y = D.ys[-1]; y = D.y[t].copy()
    sd = np.maximum(D.daily[t - 19:t + 1, :, 3].float().std(0).numpy(), 0.005)
    def gauss(v): z = norm.ppf((rankdata(v) - 0.5) / len(v)); return (z - z.mean()) / z.std()
    plain = D.day(t)['z'].copy()
    assert np.allclose(plain, gauss(y / sd), atol=1e-5)                        # option off: raw return / volatility, as before
    D.vol_dm = 1; D._cache.clear(); rel = D.day(t)['z'].copy()
    assert np.allclose(rel, gauss((y - np.median(y)) / sd), atol=1e-5)
    D.ys = [D.ys[0] + 0.3]; D.y = D.ys[-1]; D._cache.clear()                   # the whole market moves by the same amount
    assert np.allclose(D.day(t)['z'], rel, atol=1e-5)                          # ... the market-relative label does not change
    D.vol_dm = 0; D._cache.clear()
    assert not np.allclose(D.day(t)['z'], plain, atol=1e-2)                    # ... the plain one ranks low-volatility stocks higher


def test_vol_scale_inputs(tmp_path):
    D = _cpu_data(tmp_path); t = 100; idx = np.arange(0, D.N, 3)
    raw, _, _ = D.x(t, idx)
    assert raw.shape == (len(idx), 20, 10) and torch.equal(raw, D.daily[t - 19:t + 1, idx].permute(1, 0, 2).float())   # option off: unchanged
    train_mftg.vol_scale_inputs(D, 20); d, _, _ = D.x(t, idx)
    sd = D.daily[t - 19:t + 1, :, 3].float().std(0).clamp(min=0.005)           # the same volatility as --vol_label 20
    assert d.shape == (len(idx), 20, 11) and D.nv == 1
    assert torch.allclose(d[..., :4], raw[..., :4] * (sd.median() / sd[idx])[:, None, None], rtol=1e-5, atol=1e-8)
    assert torch.equal(d[..., 4:10], raw[..., 4:])
    assert torch.allclose(d[..., 10], d[:, :1, 10].expand(-1, 20))             # one value per stock, repeated over the window
    assert abs(float(D.vz[t].mean())) < 1e-4 and abs(float(D.vz[t].std()) - 1) < 0.01
    assert torch.allclose(D.vz[t], (sd.log() - sd.log().mean()) / sd.log().std(unbiased=False), atol=1e-4)
    assert abs(float((d[..., 3].std() / raw[..., 3].std())) - 1) < 0.2         # typical size of the price inputs stays the same
    with pytest.raises(AssertionError): train_mftg.vol_scale_inputs(D, 20, xmode=1)


def test_market_gate_starts_open():
    torch.manual_seed(0)
    m = MFTG(d=8, h=8, layers=1, intra=False, mkt=2, nmk=10).eval()
    d = torch.randn(5, 20, 20) * 0.01; d2 = d.clone(); d2[..., 10:] = torch.randn(5, 20, 10)   # different market state
    with torch.no_grad():
        assert torch.allclose(m(d, None), m(d2, None), atol=1e-6)


def test_extra_inputs_reach_the_model():
    torch.manual_seed(0)
    m = MFTG(d=8, h=8, layers=1, intra=False, nx=6).eval()
    d = torch.randn(5, 20, 16) * 0.01; d2 = d.clone(); d2[..., 10:] += 1.0
    with torch.no_grad():
        assert not torch.allclose(m(d, None), m(d2, None), atol=1e-4)


def test_factor_branch_starts_as_plain_model():
    torch.manual_seed(0)
    m = MFTG(d=8, h=8, layers=1, intra=False, nx=6, xmode=1).eval()
    assert m.dproj.in_features == 10                       # the daily sequence sees only the bar features
    d = torch.randn(5, 20, 10) * 0.01; xf = torch.randn(5, 6)
    with torch.no_grad():
        assert torch.allclose(m(d, None, None, xf), m(d, None), atol=1e-6)      # zero-initialised output layer
        torch.nn.init.normal_(m.xb[-1].weight)
        assert not torch.allclose(m(d, None, None, xf), m(d, None), atol=1e-4)


def test_factor_modules_keep_the_bar_path_initialisation():
    d = torch.randn(5, 20, 10) * 0.01; xf = torch.randn(5, 6)
    for xmode in (1, 2):
        torch.manual_seed(0); a = MFTG(d=8, h=8, layers=1, intra=False).eval()
        torch.manual_seed(0); b = MFTG(d=8, h=8, layers=1, intra=False, nx=6, xmode=xmode).eval()
        with torch.no_grad(): assert torch.allclose(a(d, None), b(d, None, None, xf), atol=1e-6)     # same seed -> same bar path, factor part starts at zero
    with torch.no_grad():
        torch.nn.init.normal_(b.bv.weight)                                                            # bilinear term switched on
        assert not torch.allclose(a(d, None), b(d, None, None, xf), atol=1e-4)


def test_neutral3_label_has_no_style_or_industry_part(tmp_path):
    D = _cpu_data(tmp_path, neutral=3); D.s14 = np.load(tmp_path / 'e2e' / 'sty14.npy')
    q = D.day(60); X = D.design(60, q['idx'])
    assert np.abs(X.T @ q['z']).max() / len(q['z']) < 1e-5
    Q = D.basis(60, q['idx']); assert np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-4) and Q.shape[1] == X.shape[1]


def test_projected_predictions_are_style_free(tmp_path):
    data = tmp_path / 'e2e'; _synthetic(data)
    cmd = [sys.executable, str(Path(train_mftg.__file__)), '--data', str(data), '--out', str(tmp_path / 'out'), '--name', 'p', '--blocks', '2024H2',
           '--seeds', '7', '--neutral', '3', '--proj', '1', '--hinge', '0.7', '--val_metric', 'hinge', '--refit', '1', '--epochs', '2', '--patience', '1',
           '--lookback', '20', '--d', '8', '--hidden', '8', '--layers', '1', '--stride', '10', '--device', 'cpu', '--amp', '0', '--no_intra', '1']
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    z = np.load(tmp_path / 'out' / 'p' / '2024H2_pred.npz'); log = json.loads((tmp_path / 'out' / 'p' / '2024H2_log.json').read_text())
    assert all(k in log[0]['hist'][0] for k in ('val_ic', 'val_pic', 'val_h'))
    h = log[0]['hist']; assert log[0]['best_epoch'] >= 1 and abs(log[0]['val_ic'] - max(x['val_h'] for x in h)) < 1e-9      # early stopping follows the hinge metric
    D = train_mftg.Data(str(data), 'y10', 0, torch.device('cpu'), 20, 3, intra=False); D.s14 = np.load(data / 'sty14.npy')
    for fd in np.unique(z['feature_date'])[::40]:
        m = z['feature_date'] == fd; t = int(np.where(D.dint == fd)[0][0]); X = D.design(t, z['stock'][m]); p = z['pred'][m].astype(float)
        c = [abs(np.corrcoef(p, X[:, k])[0, 1]) for k in range(X.shape[1]) if X[:, k].std() > 0]
        assert max(c) < 1e-3


def test_val_log_does_not_change_the_training(tmp_path):
    data = tmp_path / 'e2e'; _synthetic(data)
    base = [sys.executable, str(Path(train_mftg.__file__)), '--data', str(data), '--out', str(tmp_path / 'out'), '--blocks', '2024H2', '--seeds', '7',
            '--neutral', '1', '--refit', '1', '--epochs', '6', '--patience', '1', '--lookback', '20', '--d', '8', '--hidden', '8', '--layers', '1',
            '--stride', '10', '--device', 'cpu', '--amp', '0', '--no_intra', '1']
    for name, extra in [('plain', []), ('logged', ['--val_log', '1'])]:
        r = subprocess.run(base + ['--name', name] + extra, capture_output=True, text=True, timeout=600); assert r.returncode == 0, r.stderr[-2000:]
    a, b = np.load(tmp_path / 'out' / 'plain' / '2024H2_pred.npz'), np.load(tmp_path / 'out' / 'logged' / '2024H2_pred.npz')
    la, lb = (json.loads((tmp_path / 'out' / n / '2024H2_log.json').read_text())[0] for n in ('plain', 'logged'))
    assert np.array_equal(a['pred'], b['pred']) and la['best_epoch'] == lb['best_epoch'] >= 1 and len(lb['hist']) < 6 + 1 and 'val_h' in lb['hist'][0]


def test_extra_keep_selects_columns(tmp_path):
    a = np.arange(3 * 4 * 5, dtype=np.float16).reshape(3, 4, 5)
    np.save(tmp_path / 'pack.npy', a)
    (tmp_path / 'pack_names.json').write_text(json.dumps(['f0', 'f1', 'f2', 'f3', 'f4']))
    (tmp_path / 'keep.txt').write_text('f3\nf1\n')
    out = train_mftg.load_extra(tmp_path / 'pack.npy', str(tmp_path / 'keep.txt'))
    assert out.shape == (3, 4, 2) and np.array_equal(out, a[:, :, [3, 1]])
    assert np.array_equal(train_mftg.load_extra(tmp_path / 'pack.npy'), a)


def test_claim_trains_only_the_claimed_blocks(tmp_path):
    data = tmp_path / 'e2e'; _synthetic(data)
    out = tmp_path / 'out' / 'tiny'; out.mkdir(parents=True)
    np.savez(out / '2024H1_pred.npz', pred=np.zeros(1))         # block already done by the main job
    cmd = [sys.executable, str(Path(train_mftg.__file__)), '--data', str(data), '--out', str(tmp_path / 'out'), '--name', 'tiny',
           '--blocks', '2024H1,2024H2', '--seeds', '7', '--neutral', '1', '--refit', '1', '--epochs', '1', '--patience', '1',
           '--lookback', '20', '--d', '8', '--hidden', '8', '--stride', '10', '--device', 'cpu', '--amp', '0', '--no_intra', '1',
           '--extra', '1', '--xmode', '1', '--extra_cpu', '1', '--claim', '1']
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert np.load(out / '2024H1_pred.npz')['pred'].shape == (1,)          # untouched
    z = np.load(out / '2024H2_pred.npz'); assert np.isfinite(z['pred']).all() and len(z['pred']) > 1
    assert (out / 'args_claim.json').exists() and not (out / 'args.json').exists()
