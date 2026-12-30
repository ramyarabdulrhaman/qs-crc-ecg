"""Step 3. Score calibration/test pools with the int8 edge model and the cloud model.
Every recording is scored at every SNR level with 'cal' noise and, separately, with
'test' noise, so later resampling never reuses a noise segment across the split."""
import sys, time, json
import numpy as np, torch
from common import *
from importlib import import_module
T = import_module("02_train")


def table(models, X, bank, split, seed):
    """returns arrays [n, levels] for edge score, edge quality, cloud score"""
    g = torch.Generator(DEV).manual_seed(seed); X = torch.tensor(X, device=DEV); out = {k: [] for k in ("s", "q", "sf", "c")}
    for lv in SNR_LEVELS:
        snr = torch.full((len(X),), float("inf") if lv is None else float(lv), device=DEV)
        xn = add_noise(X, bank, split, snr, g)
        s, q = T.predict(models["int8"], xn); sf, _ = T.predict(models["fp32"], xn); c, _ = T.predict(models["cloud"], xn)
        for k, v in zip(("s", "q", "sf", "c"), (torch.sigmoid(s), q * 20, torch.sigmoid(sf), torch.sigmoid(c))):
            out[k].append(v.cpu().numpy())
    return {k: np.stack(v, 1).astype(np.float32) for k, v in out.items()}


def models_for(seed, edge):
    def mk(c, n):
        m = c().to(DEV); m.load_state_dict(torch.load(MODELS / f"{n}_s{seed}.pt", weights_only=True)); return m.eval()
    X, y, fold, _ = T.load(); g = torch.Generator(DEV).manual_seed(7)
    Xv = torch.tensor(X[fold == 7], device=DEV); cal = standardise(add_noise(Xv, load_bank(), "val", T.draw_snr(len(Xv), g), g))
    return dict(fp32=mk(EdgeNet, edge), int8=quantise_int8(mk(EdgeNet, edge), cal), cloud=mk(CloudNet, "cloud"))


if __name__ == "__main__":
    bank = load_bank(); X, y, fold, pat = T.load(); pool, va = fold >= 8, fold == 7
    zc = np.load(PROC / "chapman.npz") if (PROC / "chapman.npz").exists() else None
    edge = sys.argv[1] if len(sys.argv) > 1 else "edge"      # edge | edgeclean
    for seed in SEEDS:
        if (RESULTS / f"scores_{edge}_s{seed}.npz").exists(): continue        # resumable
        m = models_for(seed, edge); d = {}
        for tag, Xi, split, sd in (("val", X[va], "val", 1), ("cal", X[pool], "cal", 2), ("test", X[pool], "test", 3)):
            for k, v in table(m, Xi, bank, split, sd).items(): d[f"{tag}_{k}"] = v
        d.update(val_y=y[va], pool_y=y[pool], pool_patient=pat[pool])
        if zc is not None:
            for tag, split, sd in (("chcal", "cal", 4), ("chtest", "test", 5)):
                for k, v in table(m, zc["X"], bank, split, sd).items(): d[f"{tag}_{k}"] = v
            d["ch_y"] = zc["y"]
        np.savez(RESULTS / f"scores_{edge}_s{seed}.npz", **d); print("seed", seed, "done", flush=True)
