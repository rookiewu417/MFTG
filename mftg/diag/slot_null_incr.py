"""Seed-only reference for the 'incr_ic' column of slot_eval.py (added 2026-12-05 after the dDMVm / dDMVs results, for the record only).

How much does another seed set of the unchanged dDMV add to the candidate ensemble that holds a different seed set in the slot?
Same residual as slot_eval.py: the member regressed on industry + styles + the reference ensemble's score, RankIC of the residual.

Usage: pixi run python -W ignore mftg/diag/slot_null_incr.py     (prints; in-sample weeks)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = sys.argv[:1]
import sig_eval as S
import slot_eval as E

rows = []
for b in S.IS_BLOCKS:
    rest = [S.member(m, b) for m in E.REST]; sl = {k: E.slot([f'mach/{k}'], b) for k in ['dDMV', 'dDMV_s2', 'dDMV_s3']}
    for new, ref in [('dDMV_s3', 'dDMV'), ('dDMV_s3', 'dDMV_s2'), ('dDMV_s2', 'dDMV'), ('dDMV', 'dDMV_s2')]:
        d = pd.concat({'e': pd.concat([sl[ref]] + rest, axis=1).dropna().mean(1), 'm': sl[new]}, axis=1).dropna()
        for t in np.sort(d.index.get_level_values(0).unique())[::5]:
            g = d.loc[t]; j = g.index.to_numpy(); u = S.univ[t, j]; g, j = g[u], j[u]; y = S.Y10[t, j]; m = np.isfinite(y)
            if m.sum() < 100: continue
            g, j, y = g[m], j[m], y[m]; X = S.design(t, j)
            rows.append({'pair': f'{new} over the ensemble with {ref}', 'incr_ic': S.ric(S.resid(S.zrank(g.m.to_numpy()), np.column_stack([X, S.zrank(g.e.to_numpy())])), y)})
print(pd.DataFrame(rows).groupby('pair').incr_ic.mean().round(4).to_string())
