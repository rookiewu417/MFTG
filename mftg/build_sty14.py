"""One style design for training and evaluation of the factor version: <OUT>/mftg/sty14.npy [T, N, 14] float32.

Columns = sty_eval.STYLES (size, size_nl, beta, volatility, liquidity, momentum, rev20, rev5, bp, ep, dv, roe, leverage, growth), computed
per day with sty_eval.styles() over the day's tradable universe (winsorised z-scores, missing = 0); NaN outside the universe.
train_mftg.py (--neutral 3, --proj) and mftg/diag/hinge_eval.py read this file, so the label residual, the projection of the prediction
and the evaluation all use the same columns (together with the SW-1 industry dummies).
Usage: pixi run python -W ignore mftg/build_sty14.py
"""
import json
import numpy as np
import sty_eval as SE
from sig_eval import univ, OUT, T

X = np.full((T, univ.shape[1], len(SE.STYLES)), np.nan, np.float32)
for t in range(25, T):
    j = np.where(univ[t])[0]
    if len(j) >= 100: X[t, j] = SE.styles(t, j).to_numpy(np.float32)
np.save(OUT / 'mftg' / 'sty14.npy', X); (OUT / 'mftg' / 'sty14_names.json').write_text(json.dumps(SE.STYLES))
print(X.shape, 'days with data', int(np.isfinite(X[:, :, 0]).any(1).sum()))
