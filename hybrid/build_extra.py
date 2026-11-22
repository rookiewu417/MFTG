"""Stack the selected factor panels into extra.npy for train_mftg.py --extra 1.

out/extra.npy        [T, N, K] fp16  per-day rank-gauss over the universe, missing = 0 (same as mftg/build_extra.py)
out/extra_names.json K factor names (rel paths), in selected.csv order
Point in time: mach stores a factor at the trade date whose close it uses; the model reads day t at the close of t and
trades at the t+1 open, the same convention as the daily bars.
usage: build_extra.py [--panel DIR] [--out DIR] [--top K]
"""
import argparse, json, os
import numpy as np
import pandas as pd

H = os.environ.get('MFTG_HYBRID', 'build/hybrid')
ap = argparse.ArgumentParser()
ap.add_argument('--panel', default=f'{H}/panel'); ap.add_argument('--out', default=f'{H}/pack')
ap.add_argument('--top', type=int, default=0, help='keep only the first K of selected.csv (0 = all)')
A = ap.parse_args()
sel = pd.read_csv(f'{A.panel}/selected.csv').rel.tolist()
if A.top: sel = sel[:A.top]
p0 = np.load(f'{A.panel}/{sel[0]}.npy', mmap_mode='r'); T, N = p0.shape; K = len(sel)
os.makedirs(A.out, exist_ok=True)
X = np.lib.format.open_memmap(f'{A.out}/extra.npy', mode='w+', dtype=np.float16, shape=(T, N, K))
for k, r in enumerate(sel):
    X[:, :, k] = np.load(f'{A.panel}/{r}.npy')
    if k % 50 == 0: print(k, r, flush=True)
X.flush()
json.dump(sel, open(f'{A.out}/extra_names.json', 'w'), ensure_ascii=False, indent=0)
print('extra', (T, N, K), f'{os.path.getsize(A.out + "/extra.npy") / 2**30:.1f} GB')
