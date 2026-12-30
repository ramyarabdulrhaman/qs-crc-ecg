"""Step 4. Resampling evaluation of escalation rules. Usage: 04_evaluate.py SEED edge|edgeclean
Positive = abnormal. A recording is escalated when its edge score s >= threshold; a miss is
an abnormal recording that is not escalated."""
import json, sys, time
import numpy as np
from sklearn.metrics import roc_auc_score
from common import *

ALPHAS = (0.02, 0.05, 0.10); DELTA = 0.10; K = 4; R = 200       # strata, resplits
SCEN = [(a, b) for a in MIX for b in MIX]                              # every calibration -> deployment pair
RULES = ["Fixed 0.5", "Empirical sensitivity", "Confidence band", "Quality gate + CRC", "Marginal CRC", "Marginal HP", "Weighted CRC", "QS-CRC", "QS-CRC-HP"]


def strata(q, edges): return np.searchsorted(edges, q)                 # 0 = worst quality


def fit_rules(s, q, y, st, alpha, s_val, y_val, st_deploy, gate):
    """Return {rule: per-stratum threshold vector} using calibration data only
    (st_deploy: unlabelled deployment strata, used by Weighted CRC only)."""
    p = y == 1; sp, tp = s[p], st[p]; o = {}
    o["Fixed 0.5"] = np.full(K, 0.5)
    o["Empirical sensitivity"] = np.full(K, np.quantile(s_val[y_val == 1], alpha, method="lower"))   # clean validation set
    o["Marginal CRC"] = np.full(K, crc_threshold(sp, alpha))
    o["Marginal HP"] = np.full(K, hp_threshold(sp, alpha, DELTA))
    # poor-quality recordings always escalated, CRC on the rest
    g = np.full(K, crc_threshold(sp[tp >= gate], alpha)); g[:gate] = -np.inf; o["Quality gate + CRC"] = g
    pc = np.bincount(st, minlength=K) / len(st); pd_ = np.bincount(st_deploy, minlength=K) / len(st_deploy)
    lr = pd_ / np.maximum(pc, 1e-9); o["Weighted CRC"] = np.full(K, weighted_crc_threshold(sp, lr[tp], lr.max(), alpha))
    o["QS-CRC"] = np.array([crc_threshold(sp[tp == k], alpha) for k in range(K)])
    o["QS-CRC-HP"] = np.array([hp_threshold(sp[tp == k], alpha, DELTA / K) for k in range(K)])
    return o


def measure(s, y, st, t, cl):
    e = s >= t[st]; p = y == 1; miss = p & ~e
    d = dict(fnr=miss.sum() / p.sum(), esc=e.mean(), esc_neg=e[~p].mean(), sens_sys=(p & e & (cl >= .5)).sum() / p.sum(), spec_sys=1 - (~p & e & (cl >= .5)).sum() / (~p).sum())
    for k in range(K): d[f"fnr_k{k}"] = miss[st == k].sum() / max(1, (p & (st == k)).sum()); d[f"esc_k{k}"] = e[st == k].mean() if (st == k).any() else np.nan
    return d


if __name__ == "__main__":
    seed, tag = int(sys.argv[1]), sys.argv[2]; z = np.load(RESULTS / f"scores_{tag}_s{seed}.npz"); t0 = time.time(); r = np.random.default_rng(100 + seed)
    y, pat, yv = z["pool_y"].astype(int), z["pool_patient"], z["val_y"].astype(int); L = len(SNR_LEVELS)
    # quality-stratum edges: quartiles of predicted quality on the validation set under the "mixed" regime
    lv = r.choice(L, len(yv), p=MIX["mixed"]); qv = z["val_q"][np.arange(len(yv)), lv]; edges = np.quantile(qv, np.arange(1, K) / K)
    base = dict(edges=edges.tolist(), auc={k: [roc_auc_score(y, z[f"test_{k}"][:, l]) for l in range(L)] for k in ("s", "sf", "c")},
                quality_mean=[float(z["test_q"][:, l].mean()) for l in range(L)], quality_sd=[float(z["test_q"][:, l].std()) for l in range(L)],
                stratum_share={m: [] for m in MIX}, n_pool=len(y), n_pos=int(y.sum()), n_patients=len(np.unique(pat)))
    for l in range(L): base.setdefault("stratum_by_snr", []).append((np.bincount(strata(z["test_q"][:, l], edges), minlength=K) / len(y)).tolist())
    up = np.unique(pat); rec = []; ix = np.arange(len(y))
    for it in range(R):
        cp = r.random(len(up)) < .5; c = cp[np.searchsorted(up, pat)]                       # patient-disjoint resplit
        draw = {m: (r.choice(L, len(y), p=MIX[m]), r.choice(L, len(y), p=MIX[m])) for m in MIX}
        for cm, dm in SCEN:
            lc, ld = draw[cm][0][c], draw[dm][1][~c]
            sc, qc, yc = z["cal_s"][ix[c], lc], z["cal_q"][ix[c], lc], y[c]; sd, qd, yd, cd = z["test_s"][ix[~c], ld], z["test_q"][ix[~c], ld], y[~c], z["test_c"][ix[~c], ld]
            tc, td = strata(qc, edges), strata(qd, edges)
            for a in ALPHAS:
                T = fit_rules(sc, qc, yc, tc, a, z["val_s"][:, 0], yv, td, 1)
                # confidence band: escalate unless max(p,1-p) is high on the normal side at the validation-chosen confidence 1-alpha
                T["Confidence band"] = np.full(K, a)
                for n in RULES: rec.append((n, cm, dm, a, it, measure(sd, yd, td, T[n], cd)))
    keys = list(rec[0][-1]); M = {}
    for n, cm, dm, a, it, d in rec: M.setdefault((n, cm, dm, a), []).append([d[k] for k in keys])
    out = []
    for (n, cm, dm, a), v in M.items():
        v = np.array(v, float); f = v[:, 0]; ks = v[:, [keys.index(f"fnr_k{k}") for k in range(K)]]
        out.append(dict(rule=n, cal=cm, dep=dm, alpha=a, **{k: float(np.nanmean(v[:, i])) for i, k in enumerate(keys)}, fnr_sd=float(f.std()), viol=float((f > a).mean()),
                        worst_k=float(ks.mean(0).max()), viol_any_k=float((ks > a).any(1).mean())))
    cloud = {m: [] for m in MIX}
    for m in MIX:
        l = r.choice(L, len(y), p=MIX[m]); cl = z["test_c"][ix, l] >= .5; cloud[m] = [float(cl[y == 1].mean()), float((~cl[y == 0]).mean())]
        base["stratum_share"][m] = (np.bincount(strata(z["test_q"][ix, l], edges), minlength=K) / len(y)).tolist()
    base["cloud_all"] = cloud
    # ---------------------------------------------------- transfer to a second hospital system
    ext = []
    if "ch_y" in z:
        ych = z["ch_y"].astype(int); n = len(ych); ic = np.arange(n)
        base["auc_ext"] = {k: [roc_auc_score(ych, z[f"chtest_{k}"][:, l]) for l in range(L)] for k in ("s", "c")}
        for it in range(100):
            c = r.random(len(up)) < .5; c = c[np.searchsorted(up, pat)]; lp = r.choice(L, len(y), p=MIX["mixed"])
            sp, qp = z["cal_s"][ix[c], lp[c]], z["cal_q"][ix[c], lp[c]]; perm = r.permutation(n); loc, tst = perm[:n // 2], perm[n // 2:]
            lt = r.choice(L, n, p=MIX["mixed"]); st_, qt = z["chtest_s"][ic[tst], lt[tst]], z["chtest_q"][ic[tst], lt[tst]]; tt = strata(qt, edges); ct = z["chtest_c"][ic[tst], lt[tst]]
            lo = loc[ych[loc] == 1]
            for a in (0.05, 0.10):
                src = {"Marginal CRC": np.full(K, crc_threshold(sp[y[c] == 1], a)), "QS-CRC": np.array([crc_threshold(sp[(y[c] == 1) & (strata(qp, edges) == k)], a) for k in range(K)])}
                for nm, T in src.items(): d = measure(st_, ych[tst], tt, T, ct); ext.append((nm, a, 0, d["fnr"], d["esc"], max(d[f"fnr_k{k}"] for k in range(K))))
                for m in (25, 50, 100, 200, 400, 800, 1600):
                    j = lo[:m]; sl, ql = z["chcal_s"][j, lt[j]], strata(z["chcal_q"][j, lt[j]], edges)
                    for nm, T in {"Marginal CRC": np.full(K, crc_threshold(sl, a)), "QS-CRC": np.array([crc_threshold(sl[ql == k], a) for k in range(K)])}.items():
                        d = measure(st_, ych[tst], tt, T, ct); ext.append((nm, a, m, d["fnr"], d["esc"], max(d[f"fnr_k{k}"] for k in range(K))))
    E = {}
    for nm, a, m, f, e, w in ext: E.setdefault((nm, a, m), []).append((f, e, w))
    E = [dict(rule=k[0], alpha=k[1], n_local=k[2], fnr=float(np.mean([u[0] for u in v])), fnr_sd=float(np.std([u[0] for u in v])), viol=float(np.mean([u[0] > k[1] for u in v])),
              esc=float(np.mean([u[1] for u in v])), worst_k=float(np.mean([u[2] for u in v]))) for k, v in E.items()]
    json.dump(dict(base=base, rules=out, external=E), open(RESULTS / f"eval_{tag}_s{seed}.json", "w"), indent=1)
    print("seed", seed, round(time.time() - t0), "s")
    if seed == 0:
        print("AUC", base["auc"], "\nstrata", base["stratum_by_snr"], base["stratum_share"], "cloud", cloud)
        for o in out:
            if o["alpha"] == .05: print(f"{o['cal'][:7]:8s}->{o['dep'][:7]:8s}{o['rule']:23s} fnr {o['fnr']:.4f} viol {o['viol']:.2f} worst {o['worst_k']:.3f} esc {o['esc']:.3f} sens {o['sens_sys']:.3f} spec {o['spec_sys']:.3f} k {[round(o[f'fnr_k{k}'], 3) for k in range(K)]}")
        for o in E:
            if o["alpha"] == .05: print(o)
