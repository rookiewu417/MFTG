"""Pick the mach factors that go into the model, from panel/_stats.csv and the panels themselves.

Selection does not use the label, so the test windows leak nothing into it:
  1. drop state variables that are not factors (industry, listing age, limit flags; the model has them already);
  2. coverage: >= 50% of the universe from 2020Q1 to the last axis date on >= 95% of days, every year >= 60%;
  3. look-ahead guard: |RankIC with the next overnight gap| > GAP_MAX -> dropped and listed (report only otherwise);
  4. de-duplicate: mean daily cross-sectional correlation on every 5th day; greedy in order of coverage, a factor is
     dropped when |corr| >= --rho with one already kept.
Writes <panel>/selected[_tag].csv (kept, in order), keep[_tag].txt (same names, for --extra_keep), screen_report[_tag].csv (every factor with the reason it was dropped).
usage: screen.py [--panel DIR] [--rho 0.9] [--tag r05]
"""
import argparse, os
import numpy as np
import pandas as pd

H = os.environ.get('MFTG_HYBRID', 'build/hybrid')
STATE = ('industry/', 'list_day/', 'up_limit/', 'down_limit/')
GAP_MAX = 0.3

ap = argparse.ArgumentParser()
ap.add_argument('--panel', default=f'{H}/panel'); ap.add_argument('--rho', type=float, default=0.9)
ap.add_argument('--tag', default='', help='suffix for selected / screen_report / keep files (e.g. r05 for --rho 0.5)')
A = ap.parse_args()

st = pd.read_csv(f'{A.panel}/_stats.csv')
st['why'] = ''
st.loc[st['mode'] == 'err', 'why'] = 'error'
st.loc[(st.why == '') & st.rel.str.startswith(STATE), 'why'] = 'state variable'
ycols = [c for c in st.columns if c.startswith('cov_20')]
cov_ok = (st['first'] <= '2020-03-31') & (st['last'] >= '2026-09-01') & (st.frac_days_cov50 >= 0.95) & (st[ycols].min(1) >= 0.6)
st.loc[(st.why == '') & ~cov_ok, 'why'] = 'coverage'
st.loc[(st.why == '') & (st.ic_gap.abs() > GAP_MAX), 'why'] = 'look-ahead (overnight gap IC)'

cand = st[st.why == ''].sort_values('cov_mean', ascending=False).reset_index(drop=True)
ax = np.load(f'{H}/e2e/axes.npz', allow_pickle=True); dates = pd.DatetimeIndex(ax['dates'])
days = np.where(dates >= '2020-01-02')[0][::5]
K = len(cand); print('candidates', K, 'sample days', len(days), flush=True)
X = np.stack([np.load(f'{A.panel}/{r}.npy', mmap_mode='r')[days] for r in cand.rel], -1).astype(np.float32)   # [D,N,K]
C = np.zeros((K, K)); w = 0
for d in range(len(days)):
    x = X[d]; m = (x != 0).mean(1) > 0.5                # names with most factors present that day
    x = x[m]; x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    C += x.T @ x / len(x); w += 1
C /= w
keep = []
for i in range(K):
    j = next((k for k in keep if abs(C[i, k]) >= A.rho), None)
    if j is None: keep.append(i)
    else: cand.loc[i, 'why'] = f'dup of {cand.rel[j]} ({C[i, j]:+.2f})'
sel = cand.loc[keep, ['rel', 'cov_mean', 'ic_y10', 'icir_y10', 'ic_gap']]
T_ = f'_{A.tag}' if A.tag else ''
sel.to_csv(f'{A.panel}/selected{T_}.csv', index=False)
open(f'{A.panel}/keep{T_}.txt', 'w').write('\n'.join(sel.rel) + '\n')   # for train_mftg.py --extra_keep
np.save(f'{A.panel}/corr_candidates.npy', C.astype(np.float32)); cand[['rel']].to_csv(f'{A.panel}/corr_candidates_rels.csv', index=False)
rep = pd.concat([st[st.why != ''], cand]).drop_duplicates('rel', keep='last')
rep.to_csv(f'{A.panel}/screen_report{T_}.csv', index=False)
print('kept', len(sel), 'of', len(st))
print(rep.why.str.replace(r'dup of .*', 'duplicate', regex=True).replace('', 'kept').value_counts().to_string())
