"""Step 6. Independent re-computation of the main results from the stored scores.
Written separately from 04_evaluate.py: thresholds are found by brute force from the definition
of each rule, other random numbers are used, and pooled misses are counted directly."""
import json
import numpy as np
from scipy.stats import binom
from common import RESULTS, MIX, SEEDS, EdgeNet, CloudNet
import torch

REG = list(MIX); PAIRS = [("harsh", "resting"), ("harsh", "ambulatory"), ("mixed", "mixed"), ("harsh", "harsh"), ("resting", "harsh")]; A = .05; R = 60


def brute_crc(s, a):
    best = -np.inf; n = len(s)
    for t in np.unique(s):                                     # ascending: misses only grow
        if (np.count_nonzero(s < t) + 1) / (n + 1) <= a: best = t
        else: break
    return best


def brute_hp(s, a, d):
    best = -np.inf; n = len(s)
    for t in np.unique(s):                                     # P(Bin(n, a) <= misses) <= d  <=>  Clopper-Pearson bound <= a
        if binom.cdf(np.count_nonzero(s < t), n, a) <= d: best = t
        else: break
    return best


def auc(y, s):
    a, b = np.sort(s[y == 0]), s[y == 1]
    return (np.searchsorted(a, b, "left") + np.searchsorted(a, b, "right")).sum() / 2 / len(a) / len(b)


bad = 0
for tag in ("edge", "edgeclean"):
    acc = {}
    for sd in SEEDS:
        z = np.load(RESULTS / f"scores_{tag}_s{sd}.npz"); J = json.load(open(RESULTS / f"eval_{tag}_s{sd}.json")); y = z["pool_y"].astype(int); pat = z["pool_patient"]; g = np.random.default_rng(9000 + sd)
        for l in range(6):
            if abs(auc(y, z["test_s"][:, l]) - J["base"]["auc"]["s"][l]) > 1e-9: bad += 1; print("AUC mismatch", tag, sd, l)
        ed = J["base"]["edges"]; S, Q, TS, TQ = z["cal_s"], z["cal_q"], z["test_s"], z["test_q"]; ids = np.unique(pat)
        for it in range(R):
            half = set(g.permutation(ids)[: len(ids) // 2].tolist()); c = np.array([p in half for p in pat]); assert not set(pat[c]) & set(pat[~c])
            for a, b in PAIRS:
                la, lb = g.choice(6, len(y), p=MIX[a]), g.choice(6, len(y), p=MIX[b]); i = np.where(c & (y == 1))[0]; j = np.where(~c)[0]
                s, k = S[i, la[i]], np.digitize(Q[i, la[i]], ed, right=True); u, v = TS[j, lb[j]], np.digitize(TQ[j, lb[j]], ed, right=True); yy = y[j] == 1
                for n, th in (("Marginal CRC", [brute_crc(s, A)] * 4), ("QS-CRC", [brute_crc(s[k == q], A) for q in range(4)]), ("QS-CRC-HP", [brute_hp(s[k == q], A, .025) for q in range(4)])):
                    e = u >= np.array(th)[v]; acc.setdefault((n, a, b), []).append((np.count_nonzero(yy & ~e) / np.count_nonzero(yy), e.mean()))
    print(tag)
    for (n, a, b), v in acc.items():
        v = np.array(v); ref = [[o["fnr"], o["viol"], o["esc"]] for sd in SEEDS for o in json.load(open(RESULTS / f"eval_{tag}_s{sd}.json"))["rules"] if (o["rule"], o["cal"], o["dep"], o["alpha"]) == (n, a, b, A)]
        r = np.mean(ref, 0); d = abs(v[:, 0].mean() - r[0]); ok = d < .003 and abs(v[:, 1].mean() - r[2]) < .01; bad += not ok
        print(f"  {n:13s}{a:>8s}->{b:11s} FNR {v[:, 0].mean():.4f} (saved {r[0]:.4f})  over target {np.mean(v[:, 0] > A):.2f} ({r[1]:.2f})  escalated {v[:, 1].mean():.3f} ({r[2]:.3f}) {'ok' if ok else 'DIFFERENT'}")
print("mismatches:", bad)

# computational cost of the two networks (counted, not measured on a device)
cost = {}
for n, m in (("edge", EdgeNet()), ("cloud", CloudNet())):
    mac, act = [0], [0]
    def hook(q, i, o): mac[0] += (o.shape[-1] if o.dim() == 3 else 1) * q.weight.numel(); act[0] = max(act[0], i[0][0].numel() + o[0].numel())
    for q in m.modules():
        if isinstance(q, (torch.nn.Conv1d, torch.nn.Linear)): q.register_forward_hook(hook)
    m.eval()(torch.zeros(1, 2, 1000)); cost[n] = dict(params=sum(p.numel() for p in m.parameters()), macs=mac[0], peak_in_plus_out_values=act[0])
print(cost); json.dump(dict(mismatches=bad, cost=cost), open(RESULTS / "verification.json", "w"), indent=1)
