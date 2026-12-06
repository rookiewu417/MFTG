"""Factor pack for the factor version, read straight from the mach store.

Replaces the old pipeline's export_delta.py / build_factors.py / screen.py / build_extra.py (those went through a delta export for a
remote machine).  Runs locally in the MFTG environment; the mach store is only read.

Stages (run in order by default; --stage picks one):
  panels  every variant of <mach>/factors/catalog.csv -> <out>/panel/<key>.npy, fp16 [T, N] on the MFTG axes: per-day rank-gauss over
          the tradable universe (univ.npy), missing = 0.  <out>/stats.csv: coverage (mean, by year, first / last day with >= 50% of the
          universe), and report-only RankICs with y10, the next overnight gap ln(open(t+1)/close(t)) and the same-day return.
          Point in time: mach stores a factor at the trade date whose close it uses; the model reads day t after the close of t.
  screen  selection WITHOUT the label (the ICs above are never used, nor are the catalog's ic / icir columns, which are full-history):
            1. not a factor: state variables the model already has (industry, list_day, up_limit, down_limit);
            2. tick / order-book variants: kept out of the main pack (most are old / new values spliced inside the 2026H2X window,
               the rest start in 2024-25) -> a possible separate arm;
            3. coverage: >= 50% of the universe from 2020-03-31 at the latest until the last month of the panel, on >= 95% of the days
               since 2020-01-02, every year's mean coverage >= 60%;
            4. look-ahead guard: |RankIC with the next overnight gap| > 0.3;
            5. near-duplicates: mean cross-sectional correlation on every 5th day since 2020; greedy in order of coverage, dropped when
               |corr| >= 0.9 with a factor already kept                                              -> the WIDE set (wide.txt);
            6. the same greedy pass inside the wide set at |corr| >= 0.5                              -> the MAIN set (main.txt).
          Groups by data source (hybrid/factor_groups.py): daily / intra / ext -> main_<group>.txt, wide_<group>.txt.
          <out>/screen_report.csv lists every variant with the reason it was dropped.
  pack    <out>/extra_h.npy [T, N, K] fp16 + extra_h_names.json for a name list (default main.txt); train_mftg.py --extra_file extra_h.npy.
          Any other subset of the panels can be packed later with --names FILE --pack NAME (the panels stay on disk).
  tick    (not part of 'all'; written 2026-12-07 for the one tick-factor arm) tick / order-book variants that may join the main set, again without the label:
            the same coverage rule; not frozen; not one of the keys whose new values mach's acceptance check found below 0.98 rank correlation
            with the old ones on either exchange (docs/factor_notes.md in mach: tick_herding, tick_herding__imb); then, in order of coverage,
            |corr| < 0.5 with every wide-set factor and with every tick factor already kept (the 0.5 rule of the main set, applied against the
            whole wide set).  Writes tick_main.txt, main_t.txt (= main.txt followed by tick_main.txt) and tick_report.csv; pack with
            --stage pack --names main_t.txt --pack extra_ht (its first columns are the columns of extra_h.npy, in the same order).
usage: pixi run python hybrid/build_pack.py [--stage panels|screen|pack|tick] [--out build/mach/hybrid] [--nproc 10]
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared')); sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MACH, OUT, SHARED, load_axes

STATE = ('industry', 'list_day', 'up_limit', 'down_limit')
TICK_LOW = ('tick_herding', 'tick_herding__imb')      # mach docs/factor_notes.md, acceptance of the re-written tick factors: Shanghai 0.95-0.96
GAP_MAX = 0.3
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.0f}s]', *a, flush=True)


def rankgauss(x, ok):
    x = np.where(ok & np.isfinite(x), x, np.nan)
    r = pd.DataFrame(x).rank(axis=1).to_numpy(); n = np.isfinite(x).sum(1, keepdims=True)
    with np.errstate(all='ignore'): z = ndtri((r - 0.5) / np.maximum(n, 1))
    return np.nan_to_num(z).astype(np.float32)


def daily_ic(z, y, ok):
    out = np.full(len(z), np.nan)
    for t in range(len(z)):
        m = ok[t] & np.isfinite(y[t]) & (z[t] != 0)
        if m.sum() >= 300: out[t] = np.corrcoef(z[t, m], y[t, m])[0, 1]
    return out


def init(*a):
    global UNIV, TGT, ROW, COL, DATES, PANEL
    UNIV, TGT, ROW, COL, DATES, PANEL = a


def one(job):
    key, path = job
    try:
        import blosc2
        m = json.loads((MACH / path).with_suffix('.json').read_text()); a = blosc2.open(str(MACH / path), mode='r')[:]
        r = ROW - int(m['t_first']); ok = (r >= 0) & (r < a.shape[0])
        x = np.full((len(ROW), len(COL)), np.nan, np.float32); x[ok] = a[r[ok]][:, COL]
        z = rankgauss(x, UNIV); np.save(PANEL / f'{key}.npy', z.astype(np.float16))
        cov = ((z != 0) & UNIV).sum(1) / np.maximum(UNIV.sum(1), 1); s = dict(key=key, mode='ok')
        s['first'] = DATES[int(np.argmax(cov >= 0.5))] if (cov >= 0.5).any() else ''
        s['last'] = DATES[len(cov) - 1 - int(np.argmax(cov[::-1] >= 0.5))] if (cov >= 0.5).any() else ''
        tt = DATES >= '2020-01-02'
        s['cov_mean'] = float(cov[tt].mean()); s['frac_days_cov50'] = float((cov[tt] >= 0.5).mean())
        for y in range(2020, 2027): s[f'cov_{y}'] = float(cov[(DATES >= f'{y}-01-01') & (DATES <= f'{y}-12-31')].mean())
        for k, y in TGT.items():
            ic = daily_ic(z, y, UNIV); s[f'ic_{k}'] = float(np.nanmean(ic)); s[f'icir_{k}'] = float(np.nanmean(ic) / np.nanstd(ic))
        return s
    except Exception as ex:
        return dict(key=key, mode='err', err=repr(ex)[:300])


def stage_panels(A, cat):
    dates, codes = load_axes(); D = dates.strftime('%Y-%m-%d').to_numpy(); T, N = len(D), len(codes)
    cal = np.fromfile(MACH / 'axes' / 'calendar.i32', dtype=np.int32); mc = (MACH / 'axes' / 'codes.txt').read_text().split()
    row = pd.Index(cal).get_indexer(dates.strftime('%Y%m%d').astype(int)); col = pd.Index(mc).get_indexer(codes)
    assert (row >= 0).all() and (col >= 0).all(), 'MFTG axes not inside the mach axes'
    univ = np.load(SHARED / 'base' / 'univ.npy').astype(bool); dl = np.load(OUT / 'mftg' / 'daily.npy').astype(np.float32)
    tr = dl[:, :, 9] > 0
    gap = np.vstack([dl[1:, :, 0], np.full((1, N), np.nan, np.float32)]); gap[~np.vstack([tr[1:], np.zeros((1, N), bool)])] = np.nan
    tg = {'y10': np.load(SHARED / 'base' / 'y10.npy'), 'gap': gap, 'ret0': np.where(tr, dl[:, :, 3], np.nan)}
    tg = {k: np.where((z := rankgauss(v, univ)) == 0, np.nan, z) for k, v in tg.items()}
    panel = A.out / 'panel'; panel.mkdir(parents=True, exist_ok=True)
    jobs = [(r.key, r.path) for r in cat.itertuples()]
    log('panels', len(jobs))
    with Pool(A.nproc, initializer=init, initargs=(univ, tg, row, col, D, panel)) as pool: res = pool.map(one, jobs, chunksize=4)
    st = pd.DataFrame(res).merge(cat[['key', 'slug', 'variant', 'name', 'category', 'theme', 'frozen', 'date_first', 'date_last']], on='key')
    st.to_csv(A.out / 'stats.csv', index=False); log(st['mode'].value_counts().to_dict())


def greedy(C, order, rho, keys):
    keep, why = [], {}
    for i in order:
        j = next((k for k in keep if abs(C[i, k]) >= rho), None)
        if j is None: keep.append(i)
        else: why[keys[i]] = f'dup of {keys[j]} ({C[i, j]:+.2f})'
    return keep, why


def stage_screen(A, cat):
    from factor_groups import group
    st = pd.read_csv(A.out / 'stats.csv'); st['why'] = ''
    dates, _ = load_axes(); D = dates.strftime('%Y-%m-%d').to_numpy(); last_ok = D[-20]
    st.loc[st['mode'] != 'ok', 'why'] = 'error'
    st.loc[(st.why == '') & st.slug.isin(STATE), 'why'] = 'state variable'
    st.loc[(st.why == '') & st.category.isin(['tick', 'orderbook']), 'why'] = 'tick / order book (separate arm)'
    ycols = [c for c in st.columns if c.startswith('cov_20')]
    cov_ok = (st['first'].fillna('9') <= '2020-03-31') & (st['last'].fillna('') >= last_ok) & (st.frac_days_cov50 >= 0.95) & (st[ycols].min(1) >= 0.6)
    st.loc[(st.why == '') & ~cov_ok, 'why'] = 'coverage'
    st.loc[(st.why == '') & (st.ic_gap.abs() > GAP_MAX), 'why'] = 'look-ahead (overnight gap IC)'
    cand = st[st.why == ''].sort_values(['cov_mean', 'key'], ascending=[False, True]).reset_index(drop=True); K = len(cand)
    days = np.where(D >= '2020-01-02')[0][::5]; log('candidates', K, 'sample days', len(days))
    X = np.stack([np.load(A.out / 'panel' / f'{k}.npy', mmap_mode='r')[days] for k in cand.key], -1)        # [D, N, K] fp16
    C = np.zeros((K, K))
    for d in range(len(days)):
        x = X[d].astype(np.float32); m = (x != 0).mean(1) > 0.5; x = x[m]; x = (x - x.mean(0)) / (x.std(0) + 1e-6); C += x.T @ x / len(x)
    C /= len(days); keys = cand.key.tolist()
    wide, why9 = greedy(C, range(K), 0.9, keys); main, why5 = greedy(C, wide, 0.5, keys)
    cand['why'] = cand.key.map(why9).fillna(''); cand['main'] = cand.index.isin(main); cand['why_main'] = cand.key.map(why5).fillna('')
    cand['grp'] = cand.apply(group, axis=1)
    rep = pd.concat([st[st.why != ''], cand]); rep.to_csv(A.out / 'screen_report.csv', index=False)
    np.save(A.out / 'corr_candidates.npy', C.astype(np.float32)); (A.out / 'corr_candidates_keys.txt').write_text('\n'.join(keys) + '\n')
    w = cand[cand.why == '']; mn = w[w.main]
    for tag, d in [('wide', w), ('main', mn)]:
        (A.out / f'{tag}.txt').write_text('\n'.join(d.key) + '\n')
        for g, sel in [('daily', ['daily']), ('intra', ['intra']), ('ext', ['ext']), ('mkt', ['daily', 'intra'])]:
            (A.out / f'{tag}_{g}.txt').write_text('\n'.join(d[d.grp.isin(sel)].key) + '\n')
    off = np.abs(C[np.triu_indices(K, 1)])
    print('all variants', len(st)); print(rep.why.str.replace(r'dup of .*', 'near-duplicate (>= 0.9)', regex=True).replace('', 'kept (wide)').value_counts().to_string())
    print('wide', len(w), w.grp.value_counts().to_dict(), '| main', len(mn), mn.grp.value_counts().to_dict())
    print('candidates |corr|: median %.3f, 90%% %.3f;  max |gap IC| among candidates %.3f;  mean |y10 IC| wide %.4f (report only)'
          % (np.median(off), np.quantile(off, 0.9), cand.ic_gap.abs().max(), w.ic_y10.abs().mean()))


def stage_tick(A, cat):
    st = pd.read_csv(A.out / 'stats.csv'); dates, _ = load_axes(); D = dates.strftime('%Y-%m-%d').to_numpy(); univ = np.load(SHARED / 'base' / 'univ.npy').astype(bool)
    tk = st[st.category.isin(['tick', 'orderbook'])].copy().reset_index(drop=True); tk['why'] = ''
    ycols = [c for c in st.columns if c.startswith('cov_20')]
    cov_ok = (tk['first'].fillna('9') <= '2020-03-31') & (tk['last'].fillna('') >= D[-20]) & (tk.frac_days_cov50 >= 0.95) & (tk[ycols].min(1) >= 0.6)
    tk.loc[tk.frozen == 1, 'why'] = 'frozen'
    tk.loc[(tk.why == '') & ~cov_ok, 'why'] = 'coverage'
    tk.loc[(tk.why == '') & tk.key.isin(TICK_LOW), 'why'] = 'new values below 0.98 with the old ones (mach acceptance)'
    tk.loc[(tk.why == '') & (tk.ic_gap.abs() > GAP_MAX), 'why'] = 'look-ahead (overnight gap IC)'
    cand = tk[tk.why == ''].sort_values(['cov_mean', 'key'], ascending=[False, True]); keys = cand.key.tolist()
    wide = [l.strip() for l in (A.out / 'wide.txt').read_text().splitlines() if l.strip()]
    days = np.where(D >= '2020-01-02')[0][::5]; log('tick candidates', len(keys), 'wide', len(wide), 'sample days', len(days))
    Xa = np.stack([np.load(A.out / 'panel' / f'{k}.npy', mmap_mode='r')[days] for k in keys], -1)
    Xb = np.stack([np.load(A.out / 'panel' / f'{k}.npy', mmap_mode='r')[days] for k in wide], -1)
    C = np.zeros((len(keys), len(wide))); CT = np.zeros((len(keys), len(keys)))
    for d in range(len(days)):
        a = Xa[d].astype(np.float32); b = Xb[d].astype(np.float32); m = (b != 0).mean(1) > 0.5
        a = a[m]; b = b[m]; a = (a - a.mean(0)) / (a.std(0) + 1e-6); b = (b - b.mean(0)) / (b.std(0) + 1e-6); C += a.T @ b / len(a); CT += a.T @ a / len(a)
    C /= len(days); CT /= len(days); mx = np.abs(C).max(1); keep = []
    for i in range(len(keys)):
        j = int(np.abs(C[i]).argmax())
        if mx[i] >= 0.5: tk.loc[tk.key == keys[i], 'why'] = f'|corr| {mx[i]:.2f} with {wide[j]} (wide set)'; continue
        k = next((k for k in keep if abs(CT[i, k]) >= 0.5), None)
        if k is None: keep.append(i)
        else: tk.loc[tk.key == keys[i], 'why'] = f'|corr| {abs(CT[i, k]):.2f} with {keys[k]} (tick, kept)'
    tk['max_corr_wide'] = tk.key.map(dict(zip(keys, mx)))
    tk.to_csv(A.out / 'tick_report.csv', index=False); sel = [keys[i] for i in keep]
    main = [l.strip() for l in (A.out / 'main.txt').read_text().splitlines() if l.strip()]
    (A.out / 'tick_main.txt').write_text('\n'.join(sel) + '\n'); (A.out / 'main_t.txt').write_text('\n'.join(main + sel) + '\n')
    print('tick / order-book variants', len(tk)); print(tk.why.str.replace(r'\|corr\| .* \(wide set\)', '|corr| >= 0.5 with a wide-set factor', regex=True)
                                                      .str.replace(r'\|corr\| .* \(tick, kept\)', '|corr| >= 0.5 with a kept tick factor', regex=True).replace('', 'kept').value_counts().to_string())
    print('kept', len(sel), ':', ' '.join(sel)); print('by theme:', tk[tk.key.isin(sel)].theme.value_counts().to_dict(), '| main_t', len(main) + len(sel))


def stage_pack(A, cat):
    names = [l.strip() for l in (A.out / A.names).read_text().splitlines() if l.strip()]; K = len(names)
    p0 = np.load(A.out / 'panel' / f'{names[0]}.npy', mmap_mode='r'); T, N = p0.shape
    X = np.lib.format.open_memmap(A.out / f'{A.pack}.npy', mode='w+', dtype=np.float16, shape=(T, N, K))
    P = [np.load(A.out / 'panel' / f'{k}.npy', mmap_mode='r') for k in names]
    for s in range(0, T, 128):
        X[s:s + 128] = np.stack([p[s:s + 128] for p in P], -1)
    X.flush(); json.dump(names, open(A.out / f'{A.pack}_names.json', 'w'), ensure_ascii=False, indent=0)
    log('pack', A.pack, (T, N, K), f'{os.path.getsize(A.out / (A.pack + ".npy")) / 2**30:.1f} GB')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all'); ap.add_argument('--out', type=Path, default=OUT / 'hybrid'); ap.add_argument('--nproc', type=int, default=10)
    ap.add_argument('--names', default='main.txt'); ap.add_argument('--pack', default='extra_h')
    A = ap.parse_args(); A.out.mkdir(parents=True, exist_ok=True)
    cat = pd.read_csv(MACH / 'factors' / 'catalog.csv')
    for s in (['panels', 'screen', 'pack'] if A.stage == 'all' else [A.stage]): globals()[f'stage_{s}'](A, cat)
