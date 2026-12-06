"""End-to-end track training (Colab / ModelScope GPU): raw 5-min bars + raw daily bars -> score. No factor formulas.

Data (built from the mach store by shared/build_base.py, mftg/build_mftg.py, mftg/build_intra15s.py; packed by mftg/pack.sh) under --data:
  axes.npz, intra.npy [T,N,48,5] fp16, daily.npy [T,N,10] fp16, univ.npy, y10.npy, y5.npy, industry.npy, log_circ_mv.npy
  (--extra: extra.npy [T,N,K] fp16 from build_extra.py, appended to the daily inputs; --extra_file / --extra_keep pick a pack
   and a column subset, e.g. the hybrid mach factor pack; --xmode 1 feeds day t's extra inputs to a separate MLP branch
   instead, added to the sequence state through a zero-initialised layer; --xmode 2 adds a low-rank bilinear term of the extra inputs
   and the sequence state to the score; --xdrop p drops extra inputs while training)
  (--neutral 3 / --proj 1 / --val_metric hinge / --val_log 1: sty14.npy [T,N,14] from build_sty14.py, the style design)
Model: per-day intraday Transformer over 48 bars -> attention-pooled day vector (last --days_intra days);
       GRU over the last --lookback days of [daily bar embedding, intraday day vector, has-intraday flag] -> score.
       Options: --rnn patch (PatchTST encoder instead of the GRU), --graph k (correlation-graph peer aggregation before the head),
       --pretrain n (next-day-bar self-supervised epochs first), --sam rho (sharpness-aware minimisation),
       --weekly n (extra GRU over n weekly bars), --demean 1 / 2 (market- / industry-relative daily price inputs),
       --vol_scale n (daily price inputs scaled to the day's median volatility, own volatility as an input),
       --intra_demean 1 (market-relative intraday bars), --flow 2 (extra order-flow channels from build_flowx.py),
       --lob 1 (order-book channels from build_lob.py, 2024+).
Loss: -IC against the rank-gauss label (optionally industry+size neutralised, optionally top-quintile weighted,
optionally plus --pool_w x -IC inside the predicted top --pool_q, optionally risk-adjusted: --vol_label,
with --vol_dm 1 on the return relative to the day's median stock; --neutral 3 takes the label's residual on industry + 14 styles,
--proj 1 projects the prediction off the same design inside the loss and in the saved predictions, --hinge w adds a right-tail term on
the prediction side, --val_metric hinge stops on the validation hinge IC of the style-free score),
same windows / label / output format as weave/train.py so evaluation is shared with the Weave track.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import ndtri

H = 11
LABEL_H = {'y1': 2, 'y2': 3, 'y3': 4, 'y5': 6, 'y10': 11, 'y20': 21}   # label end = open of t+H; split() keeps every label inside its window
BLOCKS = [  # name, test_start, test_end, val_start, val_label_end, train_label_end  (same as weave/train.py)
    ('2024H2', 20240701, 20241231, 20230703, 20240628, 20230630),
    ('2025H1', 20250101, 20250630, 20240101, 20241231, 20231229),
    ('2025H2', 20250701, 20251231, 20240701, 20250630, 20240628),
    ('2026H1', 20260101, 20260630, 20250101, 20251231, 20241231),
    ('2022H2', 20220701, 20221231, 20210701, 20220630, 20210630),
    ('2023H1', 20230101, 20230630, 20220101, 20221231, 20211231),
    ('2023H2', 20230701, 20231231, 20220701, 20230630, 20220630),
    ('2024H1', 20240101, 20240630, 20230101, 20231231, 20221231),
    ('2026H2', 20260701, 20260731, 20250701, 20260630, 20250630),
    ('2026H2X', 20260701, 20261125, 20250701, 20260630, 20250630),   # same fit as 2026H2, test extended to the end of the data (CAL_END)
    ('2026H2F', 20260701, 20991231, 20250701, 20260630, 20250630),   # forward tracking: the 2026H2X fit again, test up to the end of whatever panel is given
                                                                      # (predict only: --load_model <run dir> --load_block 2026H2X)
]


def month_blocks(name):
    """Split a half-year block into monthly refits: test = one month, validation = the 12 months before it, training labels
    end where validation starts (same layout as BLOCKS, shifted month by month)."""
    b = next(x for x in BLOCKS if x[0] == name)
    out = []
    for m0 in pd.date_range(pd.Timestamp(str(b[1])), pd.Timestamp(str(b[2])), freq='MS'):
        m1 = min(m0 + pd.offsets.MonthEnd(0), pd.Timestamp(str(b[2])))
        vs = m0 - pd.DateOffset(years=1); di = lambda x: int(x.strftime('%Y%m%d'))
        out.append((f'M{m0:%Y%m}', di(m0), di(m1), di(vs), di(m0 - pd.Timedelta(days=1)), di(vs - pd.Timedelta(days=1))))
    return out


t0 = time.time()
def log(*a): print(f'[{time.time()-t0:7.0f}s]', *a, flush=True)


def load_extra(path, keep=''):
    """extra inputs [T,N,K] fp16; keep = text file of input names (one per line) -> only those columns, in that order.
    Names come from <pack>_names.json next to the pack (hybrid/build_extra.py writes extra_names.json)."""
    path = Path(path)
    if not keep: return np.load(path)
    nf = path.with_name(path.stem + '_names.json')
    names = json.loads((nf if nf.exists() else path.with_name('extra_names.json')).read_text())
    want = [l.strip() for l in Path(keep).read_text().splitlines() if l.strip()]
    idx = [names.index(w) for w in want]
    a = np.load(path, mmap_mode='r')
    out = np.empty(a.shape[:2] + (len(idx),), a.dtype)
    for s in range(0, a.shape[0], 64): out[s:s + 64] = a[s:s + 64][:, :, idx]       # chunked: fancy index on a memmap is slow
    return out


class Data:
    def __init__(self, root, label, neutral, dev, lookback, days_intra, flow=False, intra=True, mkt=False, extra=False, extra_keep='', extra_cpu=False):
        r = Path(root)
        ax = np.load(r / 'axes.npz', allow_pickle=True)
        self.dates = pd.DatetimeIndex(ax['dates']); self.codes = ax['codes']
        self.dint = self.dates.strftime('%Y%m%d').astype(int).to_numpy()
        self.T, self.N = len(self.dates), len(self.codes)
        self.univ = np.load(r / 'univ.npy'); self.ys = [np.load(r / f'{l}.npy') for l in label.split('+')]; self.y = self.ys[-1]
        self.H = max(LABEL_H[l] for l in label.split('+'))
        self.ind = np.load(r / 'industry.npy'); self.lmv = np.load(r / 'log_circ_mv.npy')
        self.neutral = neutral; self.dev = dev; self.L = lookback; self.Di = days_intra
        self.lend = np.array([self.dint[t + self.H] if t + self.H < self.T else 99999999 for t in range(self.T)])
        t1 = time.time()
        self.intra = torch.from_numpy(np.load(r / 'intra.npy', mmap_mode='r')[:]).to(dev) if intra else \
            torch.zeros((self.T, 1, 48, 5), dtype=torch.float16, device=dev).expand(-1, self.N, -1, -1)       # fp16 [T,N,48,5]
        self.daily = torch.from_numpy(np.load(r / 'daily.npy')).to(dev)                           # fp16 [T,N,10]
        self.flow = torch.from_numpy(np.load(r / 'flow.npy', mmap_mode='r')[:]).to(dev) if flow else None   # fp16 [T,N,48,2]
        self.flowx = torch.from_numpy(np.load(r / 'flow_x.npy', mmap_mode='r')[:]).to(dev) if flow >= 2 else None   # fp16 [T,N,48,3] (build_flowx.py)
        self.mkt = torch.from_numpy(np.load(r / 'market.npy')).to(dev) if mkt else None             # fp32 [T,K] (build_market.py)
        self.extra = torch.from_numpy(load_extra(r / (extra if isinstance(extra, str) else 'extra.npy'), extra_keep)) if extra else None   # fp16 [T,N,K]
        if extra and not extra_cpu: self.extra = self.extra.to(dev)        # extra_cpu: stays in host memory, gathered per batch
        self.nx = self.extra.shape[2] if extra else 0
        self.xmode = 0; self.xf = None        # xmode 1 / 2: extra inputs of day t only, for the factor branch (Data.x leaves them in self.xf)
        log('data on gpu', tuple(self.intra.shape), tuple(self.daily.shape), f'{time.time()-t1:.0f}s')
        self._cache = {}; self.train_start = 0; self.train_pool = 0; self.vol_label = 0; self.vol_dm = 0
        self.vs = None; self.vz = None; self.nv = 0     # --vol_scale: [T,N] day's median volatility / own volatility, [T,N] standardised log volatility
        self.LX = lookback; self.mm = None    # LX: days sliced per sample (> L with --weekly); mm: [T,4] market mean (--demean)
        self.mi = None                        # [T,48,4] market mean of the intraday price channels (--intra_demean)
        self.lob = None                       # fp16 [T,N,48,4] order-book channels (--lob, build_lob.py, 2024+)
        self.im = None                        # [T,N,4] fp16 mean of each stock's SW-1 industry (--demean 2)
        self.idxm = np.load(r / 'index_member.npy', mmap_mode='r') if (r / 'index_member.npy').exists() else None
        self.sty = np.load(r / 'styles.npy', mmap_mode='r') if neutral == 2 else None     # beta, volatility, liquidity, momentum
        self.s14 = None                       # [T,N,14] style design (sty14.npy: --neutral 3, --proj, pure validation metrics)

    def design(self, t, idx):
        """SW-1 industry dummies (stocks without an industry form their own group) + the 14 styles of sty14.npy, missing = 0."""
        ind = self.ind[t, idx]
        return np.column_stack([(ind == k).astype(np.float64) for k in np.unique(ind)] + [np.nan_to_num(np.asarray(self.s14[t, idx], np.float64))])

    def basis(self, t, idx):
        """Orthonormal basis [n, r] of the design's column space (float32): p - Q Q'p is the part of p the industries and styles do not span."""
        U, s, _ = np.linalg.svd(self.design(t, idx), full_matrices=False)
        return np.ascontiguousarray(U[:, s > 1e-8 * s[0]], dtype=np.float32)

    def day(self, t, need_label=True):
        key = (t, need_label)
        if key in self._cache: return self._cache[key]
        m = self.univ[t].copy()
        if need_label:
            for yk in self.ys: m &= np.isfinite(yk[t])
            if self.train_pool: m &= (self.idxm[t] & self.train_pool) > 0      # training / validation restricted to index members
        idx = np.where(m)[0]; out = {'t': t, 'idx': idx}
        if need_label and len(idx) >= 100:
            sd = 1.0
            if self.vol_label:      # risk-adjusted label: return / std of the last vol_label daily close-to-close log returns
                r = self.daily[t - self.vol_label + 1:t + 1, torch.as_tensor(idx, device=self.dev), 3].float()
                sd = np.maximum(r.std(0).cpu().numpy(), 0.005)
            yv = [(yk[t, idx] - np.median(yk[t, idx])) if self.vol_dm else yk[t, idx] for yk in self.ys]     # vol_dm: return relative to the day's median stock
            z = np.mean([ndtri((pd.Series(v / sd).rank().to_numpy() - 0.5) / len(idx)) for v in yv], 0)
            z = (z - z.mean()) / (z.std() + 1e-9)
            if self.neutral == 3:       # residual on industry + the 14 styles (the design the evaluation uses)
                X = self.design(t, idx); beta, *_ = np.linalg.lstsq(X, z, rcond=None); z = z - X @ beta; z = z / (z.std() + 1e-9)
            elif self.neutral:
                X = [np.ones(len(idx))]; ind = self.ind[t, idx]
                for k in np.unique(ind[ind >= 0]): X.append((ind == k).astype(float))
                lm = self.lmv[t, idx]; lm = np.where(np.isfinite(lm), lm, np.nanmean(lm)); X.append((lm - lm.mean()) / (lm.std() + 1e-9))
                if self.sty is not None: X += [np.asarray(self.sty[t, idx, k], np.float64) for k in range(self.sty.shape[2])]
                X = np.stack(X, 1); beta, *_ = np.linalg.lstsq(X, z, rcond=None); z = z - X @ beta; z = z / (z.std() + 1e-9)
            out['yraw'] = self.y[t, idx]; out['z'] = z.astype(np.float32)
        self._cache[key] = out
        return out

    def x(self, t, idx):
        ii = torch.as_tensor(idx, device=self.dev)
        L = self.LX
        d = self.daily[t - L + 1:t + 1, ii].permute(1, 0, 2).float()                           # [B,L,10]
        if self.im is not None: d = torch.cat([d[..., :4] - self.im[t - L + 1:t + 1, ii].permute(1, 0, 2).float(), d[..., 4:]], -1)   # relative to the industry
        elif self.mm is not None: d = torch.cat([d[..., :4] - self.mm[t - L + 1:t + 1], d[..., 4:]], -1)   # relative to the market
        self.xf = None
        if self.extra is not None:
            ie = ii if self.extra.device == ii.device else torch.as_tensor(idx)                                 # host copy (--extra_cpu)
            if self.xmode in (1, 2): self.xf = self.extra[t, ie].to(self.dev).float()                               # [B,nx] day t only
            else: d = torch.cat([d, self.extra[t - L + 1:t + 1, ie].to(self.dev).permute(1, 0, 2).float()], -1)   # [B,L,10+nx]
        if self.vs is not None:     # price channels as if the stock had the day-t median volatility; its own volatility is one more input (after the extra ones)
            d = torch.cat([d[..., :4] * self.vs[t, ii][:, None, None], d[..., 4:], self.vz[t, ii][:, None, None].expand(-1, d.shape[1], 1)], -1)
        if self.mkt is not None: d = torch.cat([d, self.mkt[t - L + 1:t + 1].expand(len(idx), -1, -1)], -1)   # [B,L,10+K]
        it = self.intra[t - self.Di + 1:t + 1, ii].permute(1, 0, 2, 3).float()                 # [B,Di,48,5]
        if self.mi is not None:     # relative to the market's path of the same bar; days without bars stay 0
            has_i = (it[..., 4].sum(-1) > 0).float()[..., None, None]                           # [B,Di,1,1]
            it = torch.cat([it[..., :4] - self.mi[t - self.Di + 1:t + 1] * has_i, it[..., 4:]], -1)
        if self.flow is not None:
            f = self.flow[t - self.Di + 1:t + 1, ii].permute(1, 0, 2, 3).float()               # [B,Di,48,2]
            has = (f.abs().sum((-1, -2), keepdim=True) > 0).float().expand(-1, -1, 48, 1)
            if self.flowx is not None: f = torch.cat([f, self.flowx[t - self.Di + 1:t + 1, ii].permute(1, 0, 2, 3).float()], -1)   # [B,Di,48,5]
            it = torch.cat([it, f, has], -1)                                                    # [B,Di,48,8] (11 with --flow 2)
        if self.lob is not None:
            l = self.lob[t - self.Di + 1:t + 1, ii].permute(1, 0, 2, 3).float()                # [B,Di,48,4]
            hl = (l.abs().sum((-1, -2), keepdim=True) > 0).float().expand(-1, -1, 48, 1)
            it = torch.cat([it, l, hl], -1)                                                     # +5 channels
        return d, it, torch.as_tensor(np.asarray(self.ind[t, idx], np.int64) + 1, device=self.dev).clamp(min=0)

    def split(self, blk, stride):
        name, fs, fe, vs, ve, te = blk
        cand = np.arange(max(self.LX, self.Di), self.T)
        if self.train_start: cand = cand[self.dint[cand] >= self.train_start]
        tr = cand[(self.lend[cand] <= te)][::stride]
        va = cand[(self.dint[cand] >= vs) & (self.lend[cand] <= ve)][::stride]
        tv = cand[(self.lend[cand] <= ve)][::stride]
        test = cand[(self.dint[cand] >= fs) & (self.dint[cand] <= fe)]
        return tr, va, tv, test


class IntraEnc(nn.Module):
    def __init__(self, d=32, layers=2, heads=4, cin=5, center=0):
        super().__init__()
        self.center = center
        self.inp = nn.Linear(cin, d); self.pos = nn.Parameter(torch.zeros(48, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.q = nn.Parameter(torch.randn(d) / d ** 0.5); self.norm = nn.LayerNorm(d)
    def forward(self, x):                               # x [M,48,5] -> [M,d]
        px = x[..., :4]                                 # ln(price / previous close): every bar carries the day's offset
        if self.center == 1: px = px - x[:, -1:, 3:4]                       # relative to the day's last close
        elif self.center == 2: px = px - x[..., 3:4].mean(1, keepdim=True)  # relative to the day's mean close
        x = torch.cat([px * 30.0, x[..., 4:5] * 48.0 - 1.0, x[..., 5:]], -1)
        h = self.enc(self.inp(x) + self.pos)
        a = torch.softmax(h @ self.q / h.shape[-1] ** 0.5, dim=1)
        return self.norm((a.unsqueeze(-1) * h).sum(1))


class RankGLU(nn.Module):
    """Score head after RankGLU (arXiv 2606.08930): a linear scoring path plus a bounded gated bottleneck branch."""
    def __init__(self, h, r=None):
        super().__init__()
        r = r or max(4, h // 4)
        self.norm = nn.LayerNorm(h); self.lin = nn.Linear(h, 1)
        self.a = nn.Linear(h, r); self.g = nn.Linear(h, r); self.out = nn.Linear(r, 1); self.drop = nn.Dropout(0.1)
    def forward(self, x):
        z = self.norm(x)
        return self.lin(z) + self.out(self.drop(torch.tanh(self.a(z) * torch.sigmoid(self.g(z)))))


class PatchEnc(nn.Module):
    """PatchTST-style temporal encoder (Nie et al., ICLR 2023): non-overlapping patches of `patch` days -> tokens ->
    Transformer; returns the token sequence like an RNN would (last token = newest patch)."""
    def __init__(self, cin, h, patch=5, layers=2, max_len=60):
        super().__init__()
        self.p = patch; self.emb = nn.Linear(cin * patch, h); self.pos = nn.Parameter(torch.zeros(max_len // patch + 1, h))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, 0.1, batch_first=True, norm_first=True), layers)
        self.norm = nn.LayerNorm(h)
    def forward(self, z):                               # z [B,L,cin] -> ([B,L//p,h], None)
        B, L, C = z.shape; L0 = L - L % self.p
        x = self.emb(z[:, L - L0:].reshape(B, L0 // self.p, self.p * C))
        return self.norm(self.enc(x + self.pos[-x.shape[1]:])), None


class CorrGraph(nn.Module):
    """Peer aggregation over a dynamic price-correlation graph (HIST / THGNN family): each stock attends to its k most
    correlated stocks of the day (60-day daily returns); the update uses the neighbour summary and the stock's deviation from it."""
    def __init__(self, h, k=10):
        super().__init__()
        self.k = k; self.q = nn.Linear(h, h); self.kv = nn.Linear(h, h)
        self.out = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Dropout(0.1), nn.Linear(h, h))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)   # starts as the plain model
    def forward(self, h, r):                            # h [B,H], r [B,L] daily log returns
        with torch.autocast(device_type=r.device.type, enabled=False):
            r = r.float(); r = r - r.mean(1, keepdim=True); r = r / (r.norm(dim=1, keepdim=True) + 1e-6)
            C = r @ r.T; C.fill_diagonal_(-2.0)
        k = min(self.k, h.shape[0] - 1)
        c, j = C.topk(k, dim=1)                         # [B,k]
        hk = self.kv(h)[j]                              # [B,k,H]
        a = torch.softmax((self.q(h).unsqueeze(1) * hk).sum(-1) / h.shape[-1] ** 0.5 + 5.0 * c, dim=1)
        s = (a.unsqueeze(-1) * hk).sum(1)
        return h + self.out(torch.cat([s, h - s], -1))


class MFTG(nn.Module):
    def __init__(self, d=32, h=64, layers=2, intra=True, cin=5, xs=0, n_ind=0, center=0, mkt=0, nmk=10, head='mlp', rnn='gru', nx=0,
                 patch=5, graph=0, lookback=60, ssl=False, weekly=0, xmode=0, xh=128, xr=8):
        super().__init__()
        self.use_intra = intra; self.cin = cin; self.no_daily = False
        self.xs = None
        self.xb = None; self.bl = None
        nxf = nx if xmode in (1, 2) else 0      # factors that enter through a branch (day t only); the daily sequence then sees only the 10 bar features
        if nxf: nx = 0
        if xs:      # cross-sectional layer: each stock attends to the other stocks of the same day (+ industry embedding)
            self.iemb = nn.Embedding(n_ind + 1, h)
            self.xs = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, 0.1, batch_first=True, norm_first=True), xs)
        self.intra = IntraEnc(d, layers, cin=cin, center=center) if intra else None
        self.mkt = mkt; self.nx = nx                                   # nx extra per-stock daily inputs (after the 10 bars)
        self.dproj = nn.Linear(10 + nx + (nmk if mkt == 1 else 0), d)  # mkt 1: market features as extra inputs
        if mkt == 2:                                                   # mkt 2: market state gates the stock features (starts open)
            self.mgate = nn.Linear(nmk, 10); nn.init.zeros_(self.mgate.weight); nn.init.zeros_(self.mgate.bias)
        gin = 2 * d + 1 if intra else d
        self.gru = PatchEnc(gin, h, patch, max_len=lookback) if rnn == 'patch' else (nn.LSTM if rnn == 'lstm' else nn.GRU)(gin, h, batch_first=True)
        self.graph = CorrGraph(h, graph) if graph else None
        self.dec = nn.Linear(h, 10) if ssl else None   # next-day daily bar from the GRU state (--pretrain)
        self.L = lookback; self.weekly = weekly         # weekly: number of 5-day bars in the long-horizon branch
        if weekly:
            self.wproj = nn.Linear(10, d); self.wgru = nn.GRU(d, h // 2, batch_first=True); self.wout = nn.Linear(h // 2, h)
            nn.init.zeros_(self.wout.weight); nn.init.zeros_(self.wout.bias)    # starts as the plain model
        self.head = RankGLU(h) if head == 'glu' else \
            nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Dropout(0.1), nn.Linear(h, 1))
        # factor modules are created last, so the same seed gives the bar path the same initial weights with and without factors
        if xmode == 1 and nxf:  # factor branch: day-t extra inputs -> MLP -> added to the sequence state; zero output = plain model at start
            self.xb = nn.Sequential(nn.Linear(nxf, xh), nn.SiLU(), nn.Dropout(0.1), nn.Linear(xh, h))
            nn.init.zeros_(self.xb[-1].weight); nn.init.zeros_(self.xb[-1].bias)
        if xmode == 2 and nxf:  # low-rank bilinear term: score += b'f + <U h, V f>; b and V start at zero = plain model at start
            self.bl = nn.Linear(nxf, 1); nn.init.zeros_(self.bl.weight); nn.init.zeros_(self.bl.bias)
            self.bu = nn.Linear(h, xr, bias=False); self.bv = nn.Linear(nxf, xr, bias=False); nn.init.zeros_(self.bv.weight)
    def forward(self, d, it, ind=None, xf=None):        # d [B,L,10], it [B,Di,48,5], ind [B] industry id + 1 (0 = none), xf [B,nx]
        hw = None
        if self.weekly:                                 # d holds 5 * weekly days: weekly bars -> small GRU, main path keeps the last L
            w = d[:, -5 * self.weekly:, :10].reshape(d.shape[0], self.weekly, 5, 10)
            wb = torch.cat([w[..., 0, 0:1], w[..., 1].amax(2, keepdim=True), w[..., 2].amin(2, keepdim=True),
                            w[..., 3].sum(2, keepdim=True)], -1) * 30.0            # first gap, max high, min low, week log return
            ow, _ = self.wgru(self.wproj(torch.cat([wb, w[..., 4:].mean(2)], -1)))
            hw = self.wout(ow[:, -1]); d = d[:, -self.L:]
        B, L, _ = d.shape
        k = 10 + self.nx
        dd = torch.cat([d[..., :4] * 30.0, d[..., 4:k]], -1)
        if self.no_daily: dd = torch.zeros_like(dd)
        if self.mkt == 1: dd = torch.cat([dd, d[..., k:]], -1)
        elif self.mkt == 2: dd = torch.cat([dd[..., :10] * 2 * torch.sigmoid(self.mgate(d[..., k:])), dd[..., 10:]], -1)
        z = self.dproj(dd)
        if self.use_intra:
            Di = it.shape[1]
            e = self.intra(it.reshape(B * Di, 48, self.cin)).reshape(B, Di, -1)
            has = (it[..., 4].abs().sum(-1, keepdim=True) > 0).float()                      # [B,Di,1]
            e = e * has
            pad = torch.zeros(B, L - Di, e.shape[-1] + 1, device=d.device, dtype=e.dtype)
            z = torch.cat([z, torch.cat([pad, torch.cat([e, has], -1)], 1)], -1)
        o, _ = self.gru(z)
        h = o[:, -1]
        if hw is not None: h = h + hw
        if self.xb is not None and xf is not None: h = h + self.xb(xf)
        if self.graph is not None: h = self.graph(h, d[..., 3])
        if self.xs is not None: h = self.xs((h + self.iemb(ind)).unsqueeze(0))[0]
        out = self.head(h).squeeze(-1)
        if self.bl is not None and xf is not None: out = out + self.bl(xf).squeeze(-1) + (self.bu(h) * self.bv(xf)).sum(-1)
        return out

    def ssl_loss(self, d):                              # self-supervised: predict day s+1's 10 bar features from the state at s
        dd = torch.cat([d[..., :4] * 30.0, d[..., 4:10 + self.nx]], -1)
        o, _ = self.gru(self.dproj(dd))
        return ((self.dec(o[:, :-1]).float() - dd[:, 1:, :10].float()) ** 2).mean()


def epoch_days(days, rng, half_life=0):
    """Training days for one epoch: a permutation, or with half_life > 0 (trading days) the same number of days drawn
    with replacement, weight halving every half_life days back from the newest training day."""
    days = np.asarray(days)
    if half_life <= 0: return rng.permutation(days)
    w = 0.5 ** ((days.max() - days) / half_life)
    return rng.choice(days, size=len(days), replace=True, p=w / w.sum())


def corr_loss(p, y, w):
    w = w / w.sum(); pc = p - (w * p).sum(); yc = y - (w * y).sum()
    return -(w * pc * yc).sum() / (torch.sqrt((w * pc * pc).sum() * (w * yc * yc).sum()) + 1e-8)


def rank_ic(p, y):
    return float(np.corrcoef(pd.Series(p).rank().to_numpy(), pd.Series(y).rank().to_numpy())[0, 1])


def pure_scores(p, y, X):
    """Style-free validation metrics for one day (same definitions as mftg/diag/hinge_eval.py): pic = RankIC of the score's residual
    on the design X, h = right-tail hinge IC corr(max(rp - Q70(rp), 0), e) with rp, e the residuals of the ranked score / ranked return on X."""
    def zr(v): r = pd.Series(v).rank().to_numpy(); return (r - r.mean()) / (r.std() + 1e-12)
    B, *_ = np.linalg.lstsq(X, np.column_stack([zr(p), zr(y)]), rcond=None); R = np.column_stack([zr(p), zr(y)]) - X @ B; rp, e = R[:, 0], R[:, 1]
    return rank_ic(rp, y), float(np.corrcoef(np.maximum(rp - np.quantile(rp, 0.7), 0), e)[0, 1])


TRAJ = {}      # --traj: (block, seed) -> [(tag, gradient step, z-scored test predictions fp16)]


def run(D, blk, seed, args):
    tr, va, tv, test = D.split(blk, args.stride)
    cand = np.arange(max(D.LX, D.Di), D.T); pre = cand[D.dint[cand] < blk[1]][::args.stride]   # pretraining days (before the test)
    torch.manual_seed(seed); np.random.seed(seed)
    ac = dict(device_type=D.dev.type, dtype=torch.bfloat16, enabled=bool(args.amp))

    @torch.no_grad()
    def predict(model, t, idx):
        model.eval(); out = []
        bs = len(idx) if model.graph is not None else args.pred_batch     # the graph needs the whole day's cross-section
        for s in range(0, len(idx), bs):
            d, it, ind = D.x(t, idx[s:s + bs])
            with torch.autocast(**ac): out.append(model(d, it, ind, D.xf).float().cpu().numpy())
        return np.concatenate(out)

    def build():
        return MFTG(args.d, args.hidden, args.layers, not args.no_intra, cin={0: 5, 1: 8}.get(args.flow, 11) + 5 * bool(args.lob), xs=args.xs,
                    n_ind=int(D.ind.max()) + 1, center=args.intra_center, mkt=args.mkt,
                    nmk=D.mkt.shape[1] if D.mkt is not None else 10, head=args.head, rnn=args.rnn, nx=D.nx + D.nv,
                    patch=args.patch, graph=args.graph, lookback=args.lookback, ssl=args.pretrain > 0, weekly=args.weekly,
                    xmode=args.xmode, xh=args.xh, xr=args.xr).to(D.dev)

    def fit(days, epochs, val_days=None, snap=None):
        model = build()
        model.no_daily = bool(args.no_daily)
        xp = list(model.xb.parameters()) if model.xb is not None else []        # factor branch: own learning rate (--xlr x lr)
        rest = [p for p in model.parameters() if all(p is not q for q in xp)]
        opt = torch.optim.AdamW([{'params': rest}] + ([{'params': xp, 'lr': args.lr * args.xlr}] if xp else []), lr=args.lr, weight_decay=args.wd)
        best, best_state, best_ep, bad, hist = -1e9, None, 0, 0, []
        rng = np.random.default_rng(seed)
        step, half = 0, -1
        if snap is not None:                # --traj: one snapshot at half of the gradient steps, one at the end of every epoch
            half = epochs * sum('z' in D.day(t) for t in days) // 2
        for pe in range(args.pretrain):     # features only (no labels): every day before the test window, incl. the label gap
            model.train(); losses = []; te = time.time()
            for t in rng.permutation(pre):
                idx = np.where(D.univ[t])[0]
                if len(idx) < 100: continue
                d, _, _ = D.x(t, idx[rng.choice(len(idx), min(len(idx), args.max_batch), replace=False)])
                with torch.autocast(**ac): loss = model.ssl_loss(d)
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0); opt.step(); losses.append(float(loss.detach()))
            log(blk[0], 'seed', seed, {'pretrain': pe + 1, 'loss': float(np.mean(losses)), 'sec': round(time.time() - te)})
        for ep in range(epochs):
            model.train(); losses = []; te = time.time()
            for t in epoch_days(days, rng, args.half_life):
                q = D.day(t)
                if 'z' not in q: continue
                n = len(q['idx']); sel = rng.choice(n, min(n, args.max_batch), replace=False)
                d, it, ind = D.x(t, q['idx'][sel]); xf = D.xf
                if args.xdrop > 0 and D.nx:     # factor dropout: each extra input off for a whole sample (all L days)
                    keep = (torch.rand(d.shape[0], 1, D.nx, device=d.device) >= args.xdrop).float() / (1 - args.xdrop)
                    if xf is not None: xf = xf * keep[:, 0]
                    else: d = torch.cat([d[..., :10], d[..., 10:10 + D.nx] * keep, d[..., 10 + D.nx:]], -1)
                w = np.ones(n, np.float32)
                if args.top_w > 0:
                    u = (pd.Series(q['z']).rank().to_numpy() - 0.5) / n; w *= 1.0 + args.top_w * (u >= 0.8)
                if args.tail_w > 0:         # emphasise both tails of the label distribution
                    u = (pd.Series(q['z']).rank().to_numpy() - 0.5) / n; w *= 1.0 + args.tail_w * ((u >= 0.8) | (u < 0.2))
                if args.cap_w > 0:          # emphasise large caps: weight grows with the circulating-cap percentile
                    lm = D.lmv[t, q['idx']]; us = (pd.Series(lm).rank().to_numpy() - 0.5) / n
                    w *= 1.0 + args.cap_w * np.nan_to_num(us, nan=0.5) ** 2
                with torch.autocast(**ac): p = model(d, it, ind, xf)
                yb, wb = torch.from_numpy(q['z'][sel]).to(D.dev), torch.from_numpy(w[sel]).to(D.dev)
                pf = p.float()
                if args.proj:               # the part of the prediction that industries + 14 styles do not span: no gradient along style directions
                    Q = torch.from_numpy(D.basis(t, q['idx'][sel])).to(D.dev); pf = pf - Q @ (Q.T @ pf)
                loss = corr_loss(pf, yb, wb)
                if args.hinge > 0:          # long-side emphasis on the prediction side: only names the model itself ranks high count
                    zp = (pf - pf.mean()) / (pf.std() + 1e-8)
                    loss = (1 - args.hinge) * loss + args.hinge * corr_loss(nn.functional.softplus(args.hinge_k * (zp - args.hinge_c)), yb, wb)
                if args.pool_w > 0:         # ordering inside the model's own top pool (where the long-only optimiser picks)
                    pm = p.detach() >= torch.quantile(p.detach().float(), 1 - args.pool_q)
                    loss = loss + args.pool_w * corr_loss(p.float()[pm], yb[pm], wb[pm])
                opt.zero_grad(set_to_none=True); loss.backward()
                if args.sam > 0:            # sharpness-aware minimisation: gradient at w + rho * g/|g|, applied at w
                    ps = [v for v in model.parameters() if v.grad is not None]
                    gn = torch.norm(torch.stack([v.grad.norm() for v in ps])) + 1e-12
                    eps = [args.sam * v.grad / gn for v in ps]
                    with torch.no_grad():
                        for v, e in zip(ps, eps): v.add_(e)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(**ac): p2 = model(d, it, ind, xf)
                    corr_loss(p2.float(), yb, wb).backward()
                    with torch.no_grad():
                        for v, e in zip(ps, eps): v.sub_(e)
                nn.utils.clip_grad_norm_(model.parameters(), 3.0); opt.step(); losses.append(float(loss.detach()))
                step += 1
                if step == half: snap(model, 'half', step); model.train()
            rec = {'ep': ep + 1, 'loss': float(np.mean(losses)), 'sec': round(time.time() - te)}
            if snap is not None: snap(model, f'ep{ep + 1}', step)
            if val_days is not None and D.s14 is not None:      # also the style-free metrics; --val_metric picks the one that stops training
                sc = []
                for t in val_days:
                    q = D.day(t)
                    if 'z' in q: pv = predict(model, t, q['idx']); sc.append((rank_ic(pv, q['yraw']), *pure_scores(pv, q['yraw'], D.design(t, q['idx']))))
                rec['val_ic'], rec['val_pic'], rec['val_h'] = (float(v) for v in np.mean(sc, 0))
                vic = rec['val_h'] if args.val_metric == 'hinge' else rec['val_ic']
            elif val_days is not None:
                vic = float(np.mean([rank_ic(predict(model, t, D.day(t)['idx']), D.day(t)['yraw']) for t in val_days if 'z' in D.day(t)]))
                rec['val_ic'] = vic
            if val_days is not None:
                if vic > best: best, best_ep, bad = vic, ep + 1, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else: bad += 1
            hist.append(rec); log(blk[0], 'seed', seed, rec)
            if val_days is not None and bad >= args.patience: break
        if best_state is not None: model.load_state_dict(best_state)
        return model, best, best_ep, hist

    ckpt = Path(args.load_model or Path(args.out) / args.name) / f'{(args.load_block if args.load_model else "") or blk[0]}_s{seed}.pt'
    if args.load_model:     # predict only, with the weights a --save_model run left for this block and seed
        saved = torch.load(ckpt, map_location=D.dev, weights_only=False)
        model = build(); model.no_daily = bool(args.no_daily); model.load_state_dict(saved['state'])
        info = {**saved['info'], 'loaded_from': str(ckpt)}
    elif args.traj:         # refit stage only, for a given number of epochs; test predictions saved along the way
        E = int(args.traj.split(',')[[int(x) for x in args.seeds.split(',')].index(seed)])
        tq = [D.day(t, need_label=False) for t in test]; snaps = []
        def snap(model, tag, step):
            p = [predict(model, q['t'], q['idx']) for q in tq]
            snaps.append((tag, step, np.concatenate([(v - v.mean()) / (v.std() + 1e-9) for v in p]).astype(np.float16)))
        torch.manual_seed(seed)                 # explicit: the same initial weights as the first-stage model of a normal run
        model, _, _, hist = fit(tv, E, snap=snap)
        info = {'val_ic': float('nan'), 'best_epoch': E, 'hist': hist, 'n_train_days': len(tv), 'traj': [(g, s) for g, s, _ in snaps]}
        TRAJ[(blk[0], seed)] = snaps
        if args.save_model:
            torch.save({'state': model.state_dict(), 'args': vars(args), 'block': blk[0], 'seed': seed,
                        'info': {k: v for k, v in info.items() if k != 'hist'}}, ckpt)
    else:
        model, vic, bep, hist = fit(tr, args.epochs, va)
        info = {'val_ic': vic, 'best_epoch': bep, 'hist': hist, 'n_train_days': len(tr)}
        if args.refit: model, _, _, _ = fit(tv, max(1, int(round(bep * 1.1))))
        if args.save_model:   # the model that made the test predictions (after the refit)
            torch.save({'state': model.state_dict(), 'args': vars(args), 'block': blk[0], 'seed': seed,
                        'info': {k: v for k, v in info.items() if k != 'hist'}}, ckpt)
    preds, meta = [], []
    for t in test:
        q = D.day(t, need_label=False); pv = predict(model, t, q['idx'])
        if args.proj:       # saved predictions are style-free too (the loss never looked at the style part of the output)
            X = D.design(t, q['idx']); pv = (pv - X @ np.linalg.lstsq(X, pv.astype(np.float64), rcond=None)[0]).astype(np.float32)
        preds.append(pv); meta.append((t, q['idx']))
    return np.concatenate(preds), meta, info


def unpack_flow(data, parts='/content/up/flow.tgz.part', name='flow.npy', done='FLOW_DONE'):
    import subprocess, os
    d = Path(data); lock = Path(f'{d}.{name}.lock')      # one lock per file: flow.npy, flow_x.npy and lob.npy unpack independently
    while not (d / name).exists():
        if not Path(f'/content/up/{done}').exists(): time.sleep(30); continue
        try: lock.mkdir()
        except FileExistsError: time.sleep(20); continue
        tmp = f'/content/_unpack_{name}'
        subprocess.run(f'mkdir -p {tmp} && cat {parts}* | tar -xzf - -C {tmp}', shell=True, check=True)
        os.replace(f'{tmp}/{name}', d / name); log(name, 'unpacked')


def unpack_dir(data, parts):
    """Extract a tgz-split bundle (top dir = basename of --data) into its parent once, under a mkdir lock."""
    import subprocess
    d = Path(data); lock = Path(str(d) + '.unpacking')
    while not (d / 'READY').exists():
        try: lock.mkdir()
        except FileExistsError: time.sleep(20); continue
        try:
            subprocess.run(f'rm -rf {d} && cat {parts}* | tar -xzf - -C {d.parent} && touch {d}/READY', shell=True, check=True); log('unpacked', d)
        finally:
            lock.rmdir()



def vol_scale_inputs(D, n, xmode=0):
    """--vol_scale: per day t and stock, sd = std of the last n daily close-to-close log returns (floor 0.005, as --vol_label).
    D.vs = universe median of sd / sd (multiplies the price channels of the whole window), D.vz = log sd standardised over the universe."""
    assert xmode == 0, '--vol_scale adds a daily input, which the --xmode 1 model does not read'
    c = D.daily[..., 3].float(); sd = torch.full((D.T, D.N), float('nan'), device=D.dev)
    for s in range(n - 1, D.T, 256):
        e = min(s + 256, D.T); sd[s:e] = c[s - n + 1:e].unfold(0, n, 1).std(-1)
    sd = sd.clamp(min=0.005); u = torch.from_numpy(D.univ).to(D.dev)
    su = torch.where(u, sd, torch.full_like(sd, float('nan'))); lv = su.log()
    mu = lv.nanmean(1, keepdim=True); sg = ((lv - mu) ** 2).nanmean(1, keepdim=True).sqrt()
    D.vs = torch.nan_to_num(su.nanmedian(1, keepdim=True).values / sd, nan=1.0)
    D.vz = torch.nan_to_num(((sd.log() - mu) / (sg + 1e-9)).clamp(-5, 5), nan=0.0); D.nv = 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/content/e2e'); ap.add_argument('--out', default='/content/out/e2e')
    ap.add_argument('--name', default='e2e'); ap.add_argument('--blocks', default='2024H2,2025H2')
    ap.add_argument('--seeds', default='7'); ap.add_argument('--label', default='y10'); ap.add_argument('--neutral', type=int, default=0, help='1 = industry+size neutral label, 2 = also beta/volatility/liquidity/momentum, 3 = industry + 14 styles (sty14.npy)')
    ap.add_argument('--top_w', type=float, default=0); ap.add_argument('--refit', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--max_batch', type=int, default=2500); ap.add_argument('--pred_batch', type=int, default=3000)
    ap.add_argument('--lookback', type=int, default=60); ap.add_argument('--days_intra', type=int, default=10)
    ap.add_argument('--d', type=int, default=32); ap.add_argument('--hidden', type=int, default=64); ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--stride', type=int, default=2); ap.add_argument('--amp', type=int, default=1)
    ap.add_argument('--no_intra', type=int, default=0); ap.add_argument('--device', default='cuda')
    ap.add_argument('--train_pool', type=int, default=0, help='index bits (1=CSI300, 2=CSI500, 4=CSI1000) restricting training samples; test predicts all')
    ap.add_argument('--tail_w', type=float, default=0, help='extra loss weight on top and bottom quintile label stocks')
    ap.add_argument('--cap_w', type=float, default=0, help='extra loss weight rising with size percentile (x^2)')
    ap.add_argument('--no_daily', type=int, default=0, help='zero the daily-bar inputs (intraday-only diagnostic)')
    ap.add_argument('--train_start', type=int, default=0, help='first feature date used for training (e.g. 20200101)')
    ap.add_argument('--unpack', default='', help='tgz part prefix to extract into dirname(--data) on first use')
    ap.add_argument('--xs', type=int, default=0, help='cross-sectional attention layers over the stocks of a day (prediction uses the whole day)')
    ap.add_argument('--monthly', type=int, default=0, help='refit every month inside each block (outputs M<yyyymm>_pred.npz)')
    ap.add_argument('--flow', type=int, default=0, help='add the 15s order-flow channels (1 = flow.npy, 2 = also flow_x.npy; 2020+)')
    ap.add_argument('--lob', type=int, default=0, help='add the 5-level order-book channels (lob.npy from build_lob.py, 2024+)')
    ap.add_argument('--intra_demean', type=int, default=0, help='subtract the tradable universe\'s mean of each 5-min bar from the intraday price channels')
    ap.add_argument('--intra_center', type=int, default=0, help='remove the day offset from intraday price channels: 1 = vs last close, 2 = vs mean close')
    ap.add_argument('--half_life', type=float, default=0, help='recency-weighted day sampling, half-life in trading days (0 = uniform)')
    ap.add_argument('--mkt', type=int, default=0, help='market-state features (market.npy): 1 = extra daily inputs, 2 = gate on the stock features')
    ap.add_argument('--head', default='mlp', choices=['mlp', 'glu'], help='score head: mlp or RankGLU')
    ap.add_argument('--rnn', default='gru', choices=['gru', 'lstm', 'patch'], help='temporal encoder (patch = PatchTST-style Transformer)')
    ap.add_argument('--patch', type=int, default=5, help='days per patch for --rnn patch')
    ap.add_argument('--graph', type=int, default=0, help='k neighbours of the 60-day return-correlation graph (0 = off; set --pred_batch above N)')
    ap.add_argument('--pool_w', type=float, default=0, help='weight of the extra IC loss inside the predicted top --pool_q of the batch')
    ap.add_argument('--pool_q', type=float, default=0.3)
    ap.add_argument('--sam', type=float, default=0, help='sharpness-aware minimisation radius rho (0 = plain AdamW)')
    ap.add_argument('--pretrain', type=int, default=0, help='epochs of next-day-bar self-supervised pretraining before the IC loss (GRU, no intraday)')
    ap.add_argument('--weekly', type=int, default=0, help='long-horizon branch over this many 5-day bars (52 = one year; 0 = off)')
    ap.add_argument('--demean', type=int, default=0, help='subtract the day\'s tradable-universe mean (1) or SW-1 industry mean (2) from the daily price channels')
    ap.add_argument('--vol_label', type=int, default=0, help='risk-adjusted label: divide returns by the std of the last N daily returns (0 = off)')
    ap.add_argument('--vol_dm', type=int, default=0, help='with --vol_label: subtract the day\'s cross-sectional median return before dividing by the volatility')
    ap.add_argument('--vol_scale', type=int, default=0, help='scale the daily price channels by (universe median / own) std of the last N daily returns as of day t; '
                    'the standardised log std is one more daily input (0 = off)')
    ap.add_argument('--extra', type=int, default=0, help='append the extra per-stock daily inputs (extra.npy: money flow, margin, reports, valuation)')
    ap.add_argument('--xdrop', type=float, default=0, help='training-time dropout on the extra inputs, per sample and input')
    ap.add_argument('--extra_file', default='extra.npy', help='file name of the extra inputs inside --data (e.g. a hybrid factor pack)')
    ap.add_argument('--extra_keep', default='', help='text file of extra input names to keep (one per line; names from <pack>_names.json)')
    ap.add_argument('--xmode', type=int, default=0, help='extra inputs: 0 = appended to every day of the daily sequence, 1 = day t only, separate MLP branch added to the sequence state, '
                    '2 = day t only, low-rank bilinear term with the sequence state added to the score')
    ap.add_argument('--xr', type=int, default=8, help='rank of the --xmode 2 bilinear term')
    ap.add_argument('--proj', type=int, default=0, help='1 = project the prediction off industry + 14 styles (sty14.npy) inside the loss and in the saved predictions')
    ap.add_argument('--hinge', type=float, default=0, help='weight of the prediction-side right-tail term: loss = (1 - w) * corr(p, z) + w * corr(softplus(k * (zscore(p) - c)), z)')
    ap.add_argument('--hinge_k', type=float, default=4.0); ap.add_argument('--hinge_c', type=float, default=0.5)
    ap.add_argument('--val_metric', default='ric', help='early stopping on: ric = raw RankIC (default), hinge = right-tail hinge IC on style-free returns (needs sty14.npy)')
    ap.add_argument('--val_log', type=int, default=0, help='1 = also log the style-free validation metrics every epoch (needs sty14.npy); does not change what is trained')
    ap.add_argument('--xh', type=int, default=128, help='hidden width of the --xmode 1 factor branch')
    ap.add_argument('--xlr', type=float, default=1.0, help='learning-rate multiplier of the --xmode 1 factor branch (< 1: the bar path learns first)')
    ap.add_argument('--extra_cpu', type=int, default=0, help='keep the extra inputs in host memory (gathered per batch; cheap with --xmode 1)')
    ap.add_argument('--save_model', type=int, default=0, help='save the final model of every block and seed as <out>/<name>/<block>_s<seed>.pt')
    ap.add_argument('--load_model', default='', help='directory of a --save_model run: skip training, predict the test window with its weights '
                    '(same model options and data layout; the test window may reach further than when it was trained)')
    ap.add_argument('--load_block', default='', help='with --load_model: block name of the saved weights to load (default: the block being predicted), '
                    'e.g. --blocks 2026H2F --load_block 2026H2X')
    ap.add_argument('--traj', default='', help='refit stage only (training + validation days, no early stopping): epochs per seed, e.g. 2,12,10 '
                    'in the order of --seeds; also writes <block>_traj_pred.npz with the test predictions at half of the gradient steps and after every epoch')
    ap.add_argument('--claim', type=int, default=0, help='helper next to a running job with the same --name: claim this --blocks list up front '
                    '(empty <block>_pred.npz placeholders, which the other process skips) and train only those blocks')
    a = ap.parse_args()
    out = Path(a.out) / a.name; out.mkdir(parents=True, exist_ok=True)
    (out / ('args_claim.json' if a.claim else 'args.json')).write_text(json.dumps(vars(a), indent=1))
    mine = set()
    if a.claim:
        for b in a.blocks.split(','):
            dst = out / f'{b}_pred.npz'
            if not dst.exists(): dst.touch(); mine.add(b)
        log('claimed', sorted(mine))
    if a.unpack: unpack_dir(a.data, a.unpack)
    if a.flow: unpack_flow(a.data)
    if a.flow >= 2: unpack_flow(a.data, '/content/up/flowx.tgz.part', 'flow_x.npy', 'FLOWX_DONE')
    if a.lob: unpack_flow(a.data, '/content/up/lob.tgz.part', 'lob.npy', 'LOB_DONE')
    D = Data(a.data, a.label, a.neutral, torch.device(a.device), a.lookback, a.days_intra, a.flow, not a.no_intra, bool(a.mkt), (a.extra_file if a.extra else False), a.extra_keep, bool(a.extra_cpu))
    if a.neutral == 3 or a.proj or a.val_log or a.val_metric != 'ric': D.s14 = np.load(Path(a.data) / 'sty14.npy', mmap_mode='r')
    D.xmode = a.xmode; D.train_start = a.train_start; D.train_pool = a.train_pool; D.vol_label = a.vol_label; D.vol_dm = a.vol_dm
    if a.vol_scale: vol_scale_inputs(D, a.vol_scale, a.xmode)
    if a.lob: D.lob = torch.from_numpy(np.load(Path(a.data) / 'lob.npy', mmap_mode='r')[:]).to(D.dev)
    if a.weekly: D.LX = max(a.lookback, 5 * a.weekly)
    if a.intra_demean:      # per day and bar: mean over tradable stocks that have bars that day
        D.mi = torch.zeros(D.T, 48, 4, device=D.dev)
        for t in range(D.T):
            x = D.intra[t].float(); w = (torch.from_numpy(D.univ[t]).to(D.dev) & (x[..., 4].sum(-1) > 0)).float()
            if w.sum() > 0: D.mi[t] = (x[..., :4] * w[:, None, None]).sum(0) / w.sum()
    if a.demean:
        u = torch.from_numpy(D.univ).to(D.dev).unsqueeze(-1).float()                          # [T,N,1]
        D.mm = (D.daily[..., :4].float() * u).sum(1) / u.sum(1).clamp(min=1)                  # [T,4]
        if a.demean == 2:     # industry mean of the same day (tradable members only); no industry / empty industry -> market mean
            g = torch.from_numpy(D.ind.astype(np.int64)).to(D.dev).clamp(min=-1) + 1        # [T,N], 0 = no industry
            K = int(g.max()) + 1
            s = torch.zeros(D.T, K, 4, device=D.dev).scatter_add_(1, g.unsqueeze(-1).expand(-1, -1, 4), D.daily[..., :4].float() * u)
            c = torch.zeros(D.T, K, 1, device=D.dev).scatter_add_(1, g.unsqueeze(-1), u)
            im = torch.where(c > 0, s / c.clamp(min=1), D.mm.unsqueeze(1)); im[:, 0] = D.mm
            D.im = torch.gather(im, 1, g.unsqueeze(-1).expand(-1, -1, 4)).half(); del s, c, im, g
    blocks = [b for b in BLOCKS if b[0] in a.blocks.split(',')]
    if a.monthly: blocks = [m for b in blocks for m in month_blocks(b[0])]
    for blk in blocks:
        dst = out / f'{blk[0]}_pred.npz'
        if dst.exists() and blk[0] not in mine: log('skip', dst); continue
        if a.claim and blk[0] not in mine: continue
        P, infos = [], []
        for s in [int(x) for x in a.seeds.split(',')]:
            p, meta, info = run(D, blk, s, a)
            o = 0; pz = np.empty_like(p)
            for t, idx in meta:
                v = p[o:o + len(idx)]; pz[o:o + len(idx)] = (v - v.mean()) / (v.std() + 1e-9); o += len(idx)
            P.append(pz); infos.append({'seed': s, **info})
            log(blk[0], 'seed', s, 'val_ic', round(info['val_ic'], 4), 'best_epoch', info['best_epoch'])
        pred = np.mean(P, 0)
        fd = np.concatenate([np.full(len(i), D.dint[t]) for t, i in meta]).astype(np.int32)
        st = np.concatenate([i for _, i in meta]).astype(np.int32)
        np.savez(dst, pred=pred.astype(np.float32), feature_date=fd, stock=st, stock_code=D.codes[st].astype('<U12'), seed_preds=np.stack(P).astype(np.float32))
        (out / f'{blk[0]}_log.json').write_text(json.dumps(infos, indent=1, default=str))
        if a.traj:      # one array per seed [snapshots, rows]; tags and steps in the log's 'traj'
            np.savez(out / f'{blk[0]}_traj_pred.npz', feature_date=fd, stock=st,
                     **{f's{i["seed"]}': np.stack([p for _, _, p in TRAJ.pop((blk[0], i['seed']))]) for i in infos})
        ics, o = [], 0
        for t, idx in meta:
            y = D.y[t, idx]; m = np.isfinite(y)
            if m.sum() > 100: ics.append(rank_ic(pred[o:o + len(idx)][m], y[m]))
            o += len(idx)
        log('==>', a.name, blk[0], 'test rankIC', round(float(np.mean(ics)), 4), 'ICIR', round(float(np.mean(ics) / np.std(ics)), 3))
    log('all done')


if __name__ == '__main__':
    main()
