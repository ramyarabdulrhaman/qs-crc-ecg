"""Step 2. Train edge screen and cloud reader. Usage: 02_train.py edge|cloud SEED [nokd]
The edge model is distilled from the cloud model of the same seed (train cloud first); "nokd" is the ablation. "cleancls" trains the
abnormality head on clean recordings only (noise-unaware screen); the quality head still sees noise.
Resumable: a checkpoint is written after every epoch."""
import json, sys, time
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from common import *

EPOCHS = {"edge": 40, "cloud": 25}; LR = {"edge": 4e-3, "cloud": 1e-3}; BS = 256


def load():
    z = np.load(PROC / "ptbxl.npz"); keep = z["y"] >= 0
    return z["X"][keep], z["y"][keep].astype(np.float32), z["fold"][keep], z["patient"][keep]


def draw_snr(B, gen, p_clean=0.25):
    """Training SNR: 25% clean (50% for cleancls), otherwise uniform in [-8, 18] dB."""
    s = torch.rand(B, generator=gen, device=DEV) * 26 - 8
    return torch.where(torch.rand(B, generator=gen, device=DEV) < p_clean, torch.full_like(s, float("inf")), s)


def qual_target(snr):                       # clean recordings are capped at 20 dB, scaled to about [-0.4, 1]
    return snr.clamp(-8, 20) / 20


@torch.no_grad()
def predict(model, X, bs=2048):
    model.eval(); o = [model(standardise(X[i:i + bs])) for i in range(0, len(X), bs)]
    return torch.cat([a for a, _ in o]), (None if o[0][1] is None else torch.cat([b for _, b in o]))


if __name__ == "__main__":
    kind, seed = sys.argv[1], int(sys.argv[2])
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(DEV).manual_seed(seed)
    X, y, fold, _ = load(); tr, va = fold <= 6, fold == 7
    Xt, yt = torch.tensor(X[tr], device=DEV), torch.tensor(y[tr], device=DEV)
    Xv, yv = torch.tensor(X[va], device=DEV), y[va]
    bank = load_bank(); vg = torch.Generator(DEV).manual_seed(999)
    sv = draw_snr(len(Xv), vg); Xvn = add_noise(Xv, bank, "val", sv, vg)          # fixed noisy validation set
    model = (EdgeNet() if kind == "edge" else CloudNet()).to(DEV)
    kd = kind == "edge" and "nokd" not in sys.argv; cc = "cleancls" in sys.argv; tag = kind + ("clean" if cc else "" if kd or kind == "cloud" else "nokd")
    if kd: teacher = CloudNet().to(DEV); teacher.load_state_dict(torch.load(MODELS / f"cloud_s{seed}.pt", weights_only=True)); teacher.eval()
    opt = torch.optim.AdamW(model.parameters(), LR[kind], weight_decay=1e-2)
    steps = len(Xt) // BS; sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR[kind], epochs=EPOCHS[kind], steps_per_epoch=steps)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    ck = MODELS / f"{tag}_s{seed}.ckpt"; best, hist, e0 = -1, [], 0
    if ck.exists():
        c = torch.load(ck, weights_only=False); model.load_state_dict(c["m"]); opt.load_state_dict(c["o"])
        sch.load_state_dict(c["s"]); best, hist, e0 = c["best"], c["hist"], c["e"] + 1
    t0 = time.time()
    for e in range(e0, EPOCHS[kind]):
        model.train(); perm = torch.randperm(len(Xt), generator=gen, device=DEV); tot = 0.0
        for b in range(steps):
            i = perm[b * BS:(b + 1) * BS]; snr = draw_snr(len(i), gen, 0.5 if cc else 0.25)
            x = standardise(add_noise(Xt[i], bank, "train", snr, gen))
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                l, q = model(x); u = torch.isinf(snr) if cc else torch.ones_like(snr, dtype=torch.bool); loss = F.binary_cross_entropy_with_logits(l[u], yt[i][u])
                if kd:
                    with torch.no_grad(): tl = teacher(x)[0]
                    loss = 0.3 * loss + 0.7 * F.binary_cross_entropy_with_logits(l[u], torch.sigmoid(tl.float())[u])
                if q is not None: loss = loss + 0.5 * F.smooth_l1_loss(q, qual_target(snr), beta=0.1)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            tot += loss.detach()
        pn, qn = predict(model, Xvn); pc, _ = predict(model, Xv)
        vl = F.binary_cross_entropy_with_logits(pn, torch.tensor(yv, device=DEV)).item()
        r = dict(epoch=e, train_loss=float(tot / steps), val_loss=vl, val_auc_noisy=roc_auc_score(yv, pn.cpu()),
                 val_auc_clean=roc_auc_score(yv, pc.cpu()))
        if qn is not None: r["val_quality_mae_db"] = float((qn - qual_target(sv)).abs().mean() * 20)
        hist.append(r); score = r["val_auc_clean"] if cc else (r["val_auc_noisy"] + r["val_auc_clean"]) / 2
        if score > best: best = score; torch.save(model.state_dict(), MODELS / f"{tag}_s{seed}.pt")
        torch.save(dict(m=model.state_dict(), o=opt.state_dict(), s=sch.state_dict(), best=best, hist=hist, e=e), ck)
    n = sum(p.numel() for p in model.parameters())
    json.dump(dict(kind=kind, seed=seed, params=n, epochs=EPOCHS[kind], lr=LR[kind], batch=BS, seconds=time.time() - t0,
                   gpu_peak_mb=torch.cuda.max_memory_allocated() / 2**20 if DEV == "cuda" else None,
                   device=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", best=best, hist=hist),
              open(RESULTS / f"train_{tag}_s{seed}.json", "w"), indent=1)
    ck.unlink(); print(tag, seed, n, hist[-1], round(time.time() - t0), "s")
