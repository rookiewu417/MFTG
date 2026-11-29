"""Early stopping uses the raw-return RankIC of the 12 months before the test window (train_mftg.py: rank_ic(pred, yraw)),
while the plain daily members train on the industry + size neutral label. Per block: style ICs of raw y10 inside that
validation window, the members' best epochs, and how flat the validation curve is near its peak.
usage: pixi run python -W ignore mftg/diag/val_style.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.argv = ['x']
import sig_eval as S
from train_mftg import BLOCKS
R = Path('/home/ivenwu/projects/MFTG/runs/mftg')
PLAIN = ['mach/Daily-Neu', 'mach/H256', 'mach/H256_s2', 'mach/C800', 'mach/C800_s2']; RISK = ['mach/dDMV', 'mach/dDMV_s2', 'mach/dDMV_s3']; INTRA = ['mach/fVOLf', 'mach/Full-Neu']
rows = []
for name, ts, te, vs, ve, _ in BLOCKS:
    if name == '2026H2': continue
    days = [t for t in range(S.T) if vs <= S.dint[t] <= ve][::5]; st = []
    for t in days:
        j = np.where(S.univ[t])[0]; y = S.Y10[t, j]; m = np.isfinite(y); j, y = j[m], y[m]
        if len(j) < 500: continue
        s = np.nan_to_num(np.asarray(S.STY[t, j, :], dtype=float)); lm = S.LMV[t, j]; lm = np.where(np.isfinite(lm), lm, np.nanmean(lm))
        st.append([S.ric(lm, y), S.ric(s[:, 0], y), S.ric(s[:, 1], y), S.ric(s[:, 2], y), S.ric(s[:, 3], y)])
    st = np.array(st).mean(0)
    def eps(runs):
        e, flat = [], []
        for r in runs:
            for lg in json.loads((R / r / f'{name}_log.json').read_text()):
                e.append(lg['best_epoch']); v = [h['val_ic'] for h in lg['hist'] if 'val_ic' in h]
                flat.append(max(v) - v[min(2, len(v) - 1)])                    # gain of the best epoch over epoch 3
        return np.mean(e), np.median(e), np.mean(flat)
    p, k, i = eps(PLAIN), eps(RISK), eps(INTRA)
    rows.append({'block': name, 'val': f'{vs}-{ve}', 'v_size': st[0], 'v_beta': st[1], 'v_vol': st[2], 'v_liq': st[3], 'v_mom': st[4],
                 'ep_plain': p[0], 'ep_plain_med': p[1], 'gain_after_ep3_plain': p[2], 'ep_risk': k[0], 'ep_intra': i[0]})
d = pd.DataFrame(rows).sort_values('block'); pd.set_option('display.width', 250)
print(d.round(3).to_string(index=False))
for c in ('v_size', 'v_beta', 'v_vol', 'v_liq', 'v_mom'):
    print(f'corr(ep_plain, {c}) {np.corrcoef(d.ep_plain, d[c])[0, 1]:+.2f} | corr(ep_risk, {c}) {np.corrcoef(d.ep_risk, d[c])[0, 1]:+.2f}   (9 blocks)')
print('== 2026H2X validation curves, plain daily members (val_ic per epoch, raw y10)')
for r in PLAIN:
    for lg in json.loads((R / r / '2026H2X_log.json').read_text()):
        print(f"  {r:16s} seed {lg['seed']:3d} best {lg['best_epoch']:2d}:", ' '.join(f"{h['val_ic']:.3f}" for h in lg['hist'] if 'val_ic' in h))
