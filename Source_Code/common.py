"""Shared configuration, models, noise mixing and risk-control rules."""
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "Dataset" / "raw", ROOT / "Dataset" / "processed"
MODELS, RESULTS, FIGS, TABLES = ROOT / "Models", ROOT / "Results", ROOT / "Figures", ROOT / "Tables"
for p in (PROC, MODELS, RESULTS, FIGS, TABLES):
    p.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [0, 1, 2, 3, 4]
NOISES = ("em", "bw", "ma")
# time-disjoint segments of every 30-min noise recording
NOISE_SEG = {"train": (0.0, 0.5), "val": (0.5, 0.6), "cal": (0.6, 0.8), "test": (0.8, 1.0)}
SNR_LEVELS = (None, 12, 6, 0, -6, -12)               # dB; None = no added noise
MIX = {                                              # P(SNR level) for each usage regime
    "resting":    (0.70, 0.20, 0.10, 0.00, 0.00, 0.00),
    "mixed":      (0.30, 0.20, 0.20, 0.20, 0.10, 0.00),
    "ambulatory": (0.05, 0.10, 0.20, 0.35, 0.30, 0.00),
    "harsh":      (0.00, 0.05, 0.10, 0.25, 0.30, 0.30),
}

def standardise(x):
    x = x - x.mean(-1, keepdim=True)
    return x / (x.std(-1, keepdim=True) + 1e-6)


def add_noise(x, bank, split, snr_db, gen):
    """Mix real NSTDB noise at a target SNR. x [B,2,T] mV; snr_db [B] (inf = clean).
    Both simultaneously recorded noise channels are used with one common gain;
    SNR = 10 log10(sum of lead variances / sum of scaled-noise variances) over the 10-s window."""
    B, _, T = x.shape; lo, hi = NOISE_SEG[split]; L = bank.shape[-1]
    a, b = int(lo * L), int(hi * L) - T
    k = torch.randint(bank.shape[0], (B,), generator=gen, device=x.device)
    s = torch.randint(a, b, (B,), generator=gen, device=x.device)
    n = bank[k[:, None, None], torch.arange(2, device=x.device)[None, :, None], (s[:, None] + torch.arange(T, device=x.device))[:, None, :]]
    n = n - n.mean(-1, keepdim=True)
    g = (x.var(-1).sum(-1) / (n.var(-1).sum(-1) + 1e-9)).sqrt() * 10 ** (-snr_db / 20)
    g = torch.where(torch.isinf(snr_db), torch.zeros_like(g), g)
    return x + g[:, None, None] * n


def load_bank():
    z = np.load(PROC / "noise.npz")
    return torch.tensor(np.stack([z[n] for n in NOISES]), device=DEV)            # [3 types, 2 channels, L]

class DS(nn.Module):
    def __init__(s, i, o, k, st):
        super().__init__()
        s.dw = nn.Conv1d(i, i, k, st, k // 2, groups=i, bias=False); s.b1 = nn.BatchNorm1d(i)
        s.pw = nn.Conv1d(i, o, 1, bias=False); s.b2 = nn.BatchNorm1d(o)

    def forward(s, x):
        return F.relu(s.b2(s.pw(F.relu(s.b1(s.dw(x))))))


class EdgeNet(nn.Module):
    """Depthwise-separable screen with a shared encoder and two scalar heads:
    abnormality logit and predicted signal quality (dB)."""
    def __init__(s, c=(16, 32, 48, 64, 96)):
        super().__init__()
        s.stem = nn.Conv1d(2, c[0], 15, 2, 7, bias=False); s.bn = nn.BatchNorm1d(c[0])
        s.blocks = nn.Sequential(*[DS(c[i], c[i + 1], 15 if i < 2 else 9, 2) for i in range(4)])
        s.drop = nn.Dropout(0.1); s.cls = nn.Linear(2 * c[-1], 1); s.qual = nn.Linear(2 * c[-1], 1)

    def forward(s, x):
        h = s.blocks(F.relu(s.bn(s.stem(x))))
        h = s.drop(torch.cat([h.mean(-1), h.amax(-1)], 1))
        return s.cls(h)[:, 0], s.qual(h)[:, 0]


class Res(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.f = nn.Sequential(nn.Conv1d(i, o, 9, st, 4, bias=False), nn.BatchNorm1d(o), nn.ReLU(), nn.Dropout(0.1),
                            nn.Conv1d(o, o, 9, 1, 4, bias=False), nn.BatchNorm1d(o))
        s.s = nn.Sequential(nn.AvgPool1d(st, st, ceil_mode=True), nn.Conv1d(i, o, 1, bias=False), nn.BatchNorm1d(o)) \
            if (st > 1 or i != o) else nn.Identity()

    def forward(s, x):
        return F.relu(s.f(x) + s.s(x))


class CloudNet(nn.Module):
    """Larger 1-D residual network that re-reads escalated recordings."""
    def __init__(s, w=64):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv1d(2, w, 15, 1, 7, bias=False), nn.BatchNorm1d(w), nn.ReLU(), nn.MaxPool1d(2))
        L, i = [], w
        for o, st in ((w, 1), (w, 1), (2 * w, 2), (2 * w, 1), (3 * w, 2), (3 * w, 1), (4 * w, 2), (4 * w, 1)):
            L.append(Res(i, o, st)); i = o
        s.blocks = nn.Sequential(*L); s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * i, 1))

    def forward(s, x):
        h = s.blocks(s.stem(x))
        return s.head(torch.cat([h.mean(-1), h.amax(-1)], 1))[:, 0], None


def quantise_int8(model, calib):
    """Post-training int8 simulation: per-channel symmetric weights, per-tensor
    affine activations (0.01-99.99 percentile range from validation data)."""
    model.eval()
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                w = m.weight; s = w.abs().reshape(w.shape[0], -1).amax(1).clamp_min(1e-8) / 127
                s = s.reshape(-1, *[1] * (w.dim() - 1)); m.weight.copy_((w / s).round().clamp(-127, 127) * s)
        layers = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.Linear))]
        rng = {}
        def rec(m, i, o):
            f = o.detach().flatten(); f = f[:: max(1, len(f) // 1_000_000)]
            rng[m] = (torch.quantile(f, 1e-4), torch.quantile(f, 1 - 1e-4))
        hs = [m.register_forward_hook(rec) for m in layers]; model(calib); [h.remove() for h in hs]
        def fq(m, i, o):
            a, b = rng[m]; a, b = min(a, 0 * a), max(b, 0 * b); s = (b - a) / 255
            return ((o - a) / s).round().clamp(0, 255) * s + a
        for m in layers:
            if not isinstance(m, nn.Linear):         # output heads keep 32-bit accumulators
                m.register_forward_hook(fq)
    return model


# ------------------------------------------------------------------ risk control
def crc_threshold(pos, alpha):
    """Largest t such that escalating when s >= t has conformal FNR bound <= alpha.
    Loss 1{s < t} on abnormal calibration scores; (k+1)/(n+1) <= alpha."""
    n = len(pos); k = int(np.floor(alpha * (n + 1) + 1e-12)) - 1       # admissible misses
    if k < 0:
        return -np.inf
    return np.sort(pos)[k] if k < n else np.inf       # strictly fewer than k+1 scores lie below


def hp_threshold(pos, alpha, delta):
    """High-probability version: largest t whose Clopper-Pearson upper bound on the
    miss rate at the chosen order statistic is <= alpha with confidence 1-delta."""
    n = len(pos)
    if n == 0:
        return -np.inf
    k = np.arange(n); ok = beta.ppf(1 - delta, k + 1, n - k) <= alpha
    return np.sort(pos)[k[ok].max()] if ok.any() else -np.inf


def weighted_crc_threshold(pos, w, wmax, alpha):
    """CRC with likelihood-ratio weights w; wmax is the weight given to the test point."""
    o = np.argsort(pos); p = pos[o]; c = np.concatenate([[0.0], np.cumsum(w[o])])[:-1]
    ok = (c + wmax) / (w.sum() + wmax) <= alpha
    return p[np.where(ok)[0].max()] if ok.any() else -np.inf
