"""Unit checks of the risk-control rules on simulated scores (method check only, not reported as results)."""
import numpy as np
from common import *
r = np.random.default_rng(0)
for a in (0.02, 0.05, 0.1):
    f, h, w = [], [], []
    for _ in range(4000):
        c = r.beta(4, 2, 300); t = crc_threshold(c, a); tst = r.beta(4, 2, 4000)
        f.append((tst < t).mean()); h.append((tst < hp_threshold(c, a, .1)).mean() > a)
        w.append(abs(weighted_crc_threshold(c, np.ones(300), 1.0, a) - t))
    assert np.mean(f) <= a + 0.001 and np.mean(h) < 0.115 and max(w) < 1e-9
    print(a, "mean FNR", np.mean(f).round(4), "HP violation", np.mean(h).round(3))
assert crc_threshold(np.ones(10), 0.05) == -np.inf
x = torch.randn(64, 2, 1000, device=DEV); b = load_bank(); g = torch.Generator(DEV).manual_seed(0)
n = add_noise(x, b, "test", torch.full((64,), 6.0, device=DEV), g) - x
print("SNR check dB", (10 * torch.log10(x.var(-1).sum(-1) / n.var(-1).sum(-1))).mean().item())
e, c = EdgeNet().to(DEV), CloudNet().to(DEV); print("params", sum(p.numel() for p in e.parameters()), sum(p.numel() for p in c.parameters()), e(x)[0].shape, c(x)[0].shape)
