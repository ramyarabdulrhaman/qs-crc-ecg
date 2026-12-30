"""Step 5. Aggregate the five seeds, write numbers.json / CSV tables, draw all figures from saved results."""
import csv, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import RESULTS, FIGS, TABLES, SEEDS, SNR_LEVELS

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": .6, "axes.axisbelow": True, "axes.edgecolor": "#888888", "legend.frameon": False, "savefig.dpi": 400, "mathtext.fontset": "stix"})
BLUE, ORANGE, AQUA, INK, MUTE = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
REG = ["resting", "mixed", "ambulatory", "harsh"]; LV = ["Clean"] + [str(v) for v in SNR_LEVELS[1:]]
TAGS = {"edge": "Noise-aware screen", "edgeclean": "Noise-unaware screen"}


def save(f, n):
    for e in ("png", "pdf"): f.savefig(FIGS / f"{n}.{e}", bbox_inches="tight", facecolor="white")
    plt.close(f)


J = {t: [json.load(open(RESULTS / f"eval_{t}_s{s}.json")) for s in SEEDS] for t in TAGS}
R, E, N = {}, {}, {}
for t in TAGS:
    for j in J[t]:
        for o in j["rules"]: R.setdefault((t, o["rule"], o["cal"], o["dep"], o["alpha"]), []).append(o)
        for o in j["external"]: E.setdefault((t, o["rule"], o["alpha"], o["n_local"]), []).append(o)
g = lambda k, f: float(np.mean([o[f] for o in R[k]])); e = lambda k, f: float(np.mean([o[f] for o in E[k]]))
base = lambda t, k: np.array([j["base"][k] for j in J[t]]); auc = lambda t, k: np.array([j["base"]["auc"][k] for j in J[t]]); axt = lambda t, k: np.array([j["base"]["auc_ext"][k] for j in J[t]])
RULES = list(dict.fromkeys(k[1] for k in R))

# ------------------------------------------------------------------ tables
F = ["fnr", "fnr_sd", "viol", "worst_k", "viol_any_k", "esc", "esc_neg", "sens_sys", "spec_sys"] + [f"fnr_k{k}" for k in range(4)] + [f"esc_k{k}" for k in range(4)]
with open(TABLES / "all_rules.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["screen", "rule", "calibration", "deployment", "alpha"] + F)
    for k in sorted(R): w.writerow(list(k) + [round(g(k, x), 5) for x in F])
with open(TABLES / "external.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["screen", "rule", "alpha", "local_abnormal_labels", "fnr", "fnr_sd", "viol", "esc", "worst_k"])
    for k in sorted(E): w.writerow(list(k) + [round(e(k, x), 5) for x in ("fnr", "fnr_sd", "viol", "esc", "worst_k")])
N["auc"] = {t: {k: [auc(t, k).mean(0).tolist(), auc(t, k).std(0, ddof=1).tolist()] for k in ("s", "sf", "c")} for t in TAGS}
N["auc_ext"] = {t: {k: [axt(t, k).mean(0).tolist(), axt(t, k).std(0, ddof=1).tolist()] for k in ("s", "c")} for t in TAGS}
N["cloud_all"] = {m: np.mean([j["base"]["cloud_all"][m] for j in J["edge"]], 0).tolist() for m in REG}
off = [(a, b) for a in REG for b in REG]
N["grid"] = {t: {r: dict(max_fnr=max((g((t, r, a, b, .05), "fnr"), a, b) for a, b in off), max_viol=max((g((t, r, a, b, .05), "viol"), a, b) for a, b in off),
                         n_over=sum(g((t, r, a, b, .05), "fnr") > .05 for a, b in off), n_over_05=sum(g((t, r, a, b, .05), "fnr") > .0505 for a, b in off),
                         max_worst=max((g((t, r, a, b, .05), "worst_k"), a, b) for a, b in off), mean_esc=float(np.mean([g((t, r, a, b, .05), "esc") for a, b in off]))) for r in RULES} for t in TAGS}
H = {k: [json.load(open(RESULTS / f"train_{k}_s{s}.json")) for s in SEEDS] for k in ("edge", "edgenokd", "edgeclean", "cloud")}
best = lambda h, k: max(h["hist"], key=lambda r: r["val_auc_clean"] + (0 if k == "edgeclean" else r["val_auc_noisy"]))      # same criterion as 02_train.py
N["val"] = {k: {m: [float(np.mean([best(h, k)[m] for h in v])), float(np.std([best(h, k)[m] for h in v], ddof=1))] for m in ("val_auc_clean", "val_auc_noisy")} for k, v in H.items()}
N["train"] = {k: dict(params=v[0]["params"], seconds=float(np.mean([h["seconds"] for h in v])), gpu_mb=float(np.max([h["gpu_peak_mb"] for h in v]))) for k, v in H.items()}
N["stratum_by_snr"] = base("edge", "stratum_by_snr").mean(0).tolist()
PREV = [.05, .1, .2, .4, .59]
N["prevalence"] = {r: {str(p): p * (1 - g(("edge", r, "mixed", "mixed", a), "fnr")) + (1 - p) * g(("edge", r, "mixed", "mixed", a), "esc_neg") for p in PREV} | {"esc_neg": g(("edge", r, "mixed", "mixed", a), "esc_neg")}
                   for r in ("QS-CRC", "QS-CRC-HP") for a in (.05,)}
N["prevalence10"] = {r: {str(p): p * (1 - g(("edge", r, "mixed", "mixed", .1), "fnr")) + (1 - p) * g(("edge", r, "mixed", "mixed", .1), "esc_neg") for p in PREV} for r in ("QS-CRC", "QS-CRC-HP")}
json.dump(N, open(RESULTS / "numbers.json", "w"), indent=1)

# ------------------------------------------------------------------ Plot: architecture
f, ax = plt.subplots(figsize=(7.2, 3.25)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 47)
def box(x, y, w, h, t, c="#ffffff", ec="#444444", fs=8.6, b=False): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1", fc=c, ec=ec, lw=.9)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if b else "normal", linespacing=1.25)
def arr(a, b, c="#444444", ls="-"): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1, color=c, ls=ls, shrinkA=0, shrinkB=0))
ax.add_patch(FancyBboxPatch((.5, 14.5), 70, 31.5, boxstyle="round,pad=0,rounding_size=1.2", fc="#f3f8fe", ec=BLUE, lw=.9)); ax.text(2, 43.2, "On-device (wearable node)", fontsize=9.2, color=INK, weight="bold")
ax.add_patch(FancyBboxPatch((74, 14.5), 25.5, 31.5, boxstyle="round,pad=0,rounding_size=1.2", fc="#fef5f0", ec=ORANGE, lw=.9)); ax.text(75.5, 43.2, "Server / clinician", fontsize=9.2, color=INK, weight="bold")
box(2, 24, 11.5, 11, "ECG leads\nI and II\n10 s, 100 Hz"); box(17, 24, 13, 11, "int8 encoder\n14,690\nparameters"); box(34, 32.5, 14.5, 7, "abnormality\nscore $s$"); box(34, 19.5, 14.5, 7, "predicted\nquality $q$")
box(52, 19.5, 16.5, 7, "stratum $k(q)$ and\nthreshold $\\hat{\\tau}_k$"); box(52, 32.5, 16.5, 7, "$s \\geq \\hat{\\tau}_{k(q)}$ ?", b=True); box(76, 32.5, 21, 7, "escalated ECG:\nlarger model, reader"); box(76, 19.5, 21, 7, "labelled feedback")
arr((13.8, 29.5), (16.8, 29.5)); arr((30.3, 31), (33.8, 35.5)); arr((30.3, 28), (33.8, 23.5)); arr((48.8, 36), (51.8, 36)); arr((48.8, 23), (51.8, 23)); arr((60.2, 26.8), (60.2, 32.2)); arr((68.8, 36), (75.8, 36), ORANGE); ax.text(72.3, 37.2, "yes", fontsize=8, color=INK, ha="center")
arr((86.5, 32.2), (86.5, 26.8)); ax.text(60.2, 41.4, "no: keep on device", fontsize=8, color=INK, ha="center")
box(20, 1, 60, 10, "Calibration on abnormal recordings, per quality stratum:\nlargest threshold with $(m_k+1)/(n_k+1)\\leq\\alpha$ (QS-CRC)\nor its Clopper-Pearson version (QS-CRC-HP)", fs=8.3)
ax.plot([86.5, 86.5], [19.2, 6.2], color="#444444", lw=1, ls="--"); arr((86.5, 6.2), (80.5, 6.2), "#444444", "--"); arr((60.2, 11.3), (60.2, 19.2)); save(f, "fig1_architecture")

# ------------------------------------------------------------------ Plot: discrimination and quality strata
f, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.75)); x = np.arange(6)
for (t, k), c, m, l in ((("edge", "c"), INK, "s", "Server model (4.18 M)"), (("edge", "s"), BLUE, "o", "Noise-aware edge (14.7 k)"), (("edgeclean", "s"), ORANGE, "^", "Noise-unaware edge (14.7 k)")):
    v = auc(t, k); a.errorbar(x, v.mean(0), v.std(0, ddof=1), color=c, marker=m, ms=5, lw=1.8, capsize=2, label=l)
a.set_xticks(x, LV); a.set_xlabel("Signal-to-noise ratio (dB)"); a.set_ylabel("ROC-AUC"); a.set_ylim(.58, .96); a.legend(fontsize=8, loc="lower left"); a.set_title("(a)", loc="left", fontsize=10)
S = base("edge", "stratum_by_snr").mean(0); bt = np.zeros(6); cs = ["#0b3d78", "#257de0", "#86b8f0", "#d3e5fa"]
for k in range(4): b.bar(x, S[:, k], .68, bottom=bt, color=cs[k], edgecolor="white", lw=1, label=f"Q{k + 1}" + (" (worst)" if k == 0 else " (best)" if k == 3 else "")); bt += S[:, k]
b.set_xticks(x, LV); b.set_xlabel("True signal-to-noise ratio (dB)"); b.set_ylabel("Share of recordings"); b.grid(False); b.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.17), handlelength=1, columnspacing=.9); b.set_title("(b)", loc="left", fontsize=10, x=-.13)
f.tight_layout(w_pad=2); save(f, "fig2_auc_strata")

# ------------------------------------------------------------------ Plot: FNR over the full calibration x deployment grid
cm = LinearSegmentedColormap.from_list("d", ["#257de0", "#f0f0f0", "#ec4647"]); nm = TwoSlopeNorm(5, 0, 14); RR = ["Marginal CRC", "Weighted CRC", "QS-CRC", "QS-CRC-HP"]
f, A = plt.subplots(2, 4, figsize=(7.2, 4.1), sharex=True, sharey=True)
for i, t in enumerate(TAGS):
    for j, r in enumerate(RR):
        a = A[i, j]; M = np.array([[100 * g((t, r, c, d, .05), "fnr") for d in REG] for c in REG]); im = a.imshow(M, cmap=cm, norm=nm); a.grid(False); [s.set_visible(False) for s in a.spines.values()]
        for u in range(4):
            for v in range(4): a.text(v, u, f"{M[u, v]:.1f}", ha="center", va="center", fontsize=8.5, color="white" if M[u, v] > 11 or M[u, v] < 1.2 else INK, weight="bold" if M[u, v] > 5.05 else "normal")
        a.set_xticks(range(4), ["rest", "mixed", "amb.", "harsh"], fontsize=8); a.set_yticks(range(4), ["rest", "mixed", "amb.", "harsh"], fontsize=8); a.tick_params(length=0)
        if i == 0: a.set_title(r, fontsize=9.5)
        if j == 0: a.set_ylabel(("Noise-aware" if t == "edge" else "Noise-unaware") + "\nCalibration regime", fontsize=9)
        if i == 1: a.set_xlabel("Deployment regime", fontsize=9)
f.tight_layout(h_pad=.6, w_pad=.5); cb = f.colorbar(im, ax=A, shrink=.7, pad=.015, ticks=[0, 2.5, 5, 9.5, 14]); cb.set_label("Mean FNR (%)", fontsize=9); cb.outline.set_visible(False); save(f, "fig3_fnr_grid")

# ------------------------------------------------------------------ Plot: hidden failure inside quality strata
f, A = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True); x = np.arange(4)
for a, (t, m) in zip(A, (("edge", "harsh"), ("edgeclean", "harsh"))):
    for i, (r, c, h) in enumerate((("Marginal CRC", "#9a9a9a", ""), ("Quality gate + CRC", ORANGE, ""), ("QS-CRC", BLUE, ""))):
        v = np.array([[o[f"fnr_k{k}"] for k in range(4)] for o in R[t, r, m, m, .05]]) * 100; a.bar(x + (i - 1) * .27, v.mean(0), .25, yerr=v.std(0, ddof=1), color=c, label=r, error_kw=dict(lw=.8, ecolor="#444444"))
    a.axhline(5, color=INK, lw=1, ls="--"); a.set_xticks(x, ["Q1 (worst)", "Q2", "Q3", "Q4 (best)"]); a.set_xlabel("Signal-quality stratum"); a.set_title(f"{TAGS[t]}, harsh regime", fontsize=9.5); a.grid(axis="x", visible=False)
A[0].text(-.45, 5.35, "target 5%", fontsize=8, color=INK); A[0].set_ylabel("FNR within stratum (%)"); A[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, .98)); f.tight_layout(); save(f, "fig4_strata_fnr")

# ------------------------------------------------------------------ Plot: traffic against realised risk, and prevalence
f, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.75))
for r, c, m in (("Marginal CRC", "#8a8a8a", "s"), ("QS-CRC", BLUE, "o"), ("QS-CRC-HP", AQUA, "^")):
    k = [("edge", r, "mixed", "mixed", q) for q in (.02, .05, .10)]; a.plot([100 * g(q, "fnr") for q in k], [100 * g(q, "esc") for q in k], color=c, marker=m, ms=6, lw=1.6, label=r)
k = ("edge", "Fixed 0.5", "mixed", "mixed", .05); a.plot(100 * g(k, "fnr"), 100 * g(k, "esc"), "D", color=ORANGE, ms=6, label="Fixed threshold 0.5"); a.set_xlabel("Realised FNR (%)"); a.set_ylabel("Recordings escalated (%)"); a.legend(fontsize=8); a.set_title("(a)", loc="left", fontsize=10)
p = np.linspace(.01, .6, 60)
for q, c, l in ((.02, "#0b3d78", "$\\alpha$ = 2%"), (.05, BLUE, "$\\alpha$ = 5%"), (.10, "#86b8f0", "$\\alpha$ = 10%")):
    k = ("edge", "QS-CRC", "mixed", "mixed", q); y = 100 * (p * (1 - g(k, "fnr")) + (1 - p) * g(k, "esc_neg")); b.plot(100 * p, y, color=c, lw=2); b.text(61, y[-1], l, va="center", fontsize=8.5, color=INK)
b.set_xlim(0, 74); b.set_xticks(range(0, 61, 10)); b.set_ylim(0, 100); b.set_xlabel("Prevalence of abnormal recordings (%)"); b.set_ylabel("Recordings escalated (%)"); b.set_title("(b)", loc="left", fontsize=10); f.tight_layout(w_pad=2); save(f, "fig5_traffic")

# ------------------------------------------------------------------ Plot: transfer to the second hospital system
f, A = plt.subplots(1, 3, figsize=(7.2, 2.6)); nl = [0, 25, 50, 100, 200, 400, 800, 1600]; x = np.arange(len(nl))
for a, (y, l) in zip(A, (("fnr", "FNR (%)"), ("worst_k", "Worst-stratum FNR (%)"), ("esc", "Recordings escalated (%)"))):
    for r, c, m in (("Marginal CRC", "#8a8a8a", "s"), ("QS-CRC", BLUE, "o")):
        v = np.array([100 * e(("edge", r, .05, n), y) for n in nl]); a.plot(x[1:], v[1:], color=c, marker=m, ms=5, lw=1.6, label=r); a.plot(x[0], v[0], color=c, marker=m, ms=6, mfc="white", mew=1.4)
        if y == "fnr": s = np.array([100 * e(("edge", r, .05, n), "fnr_sd") for n in nl]); a.fill_between(x[1:], np.maximum(v - s, 0)[1:], (v + s)[1:], color=c, alpha=.15, lw=0)
    if y != "esc": a.axhline(5, color=INK, lw=1, ls="--")
    a.set_xticks(x, ["none"] + nl[1:], rotation=45, fontsize=8); a.set_title(l, fontsize=9.5)
A[1].set_xlabel("Local abnormal calibration recordings"); A[2].legend(fontsize=8); f.tight_layout(w_pad=1); save(f, "fig6_external")

# ------------------------------------------------------------------ supplementary: training curves
f, A = plt.subplots(1, 2, figsize=(7.2, 2.6))
for a, k in zip(A, ("edge", "cloud")):
    for q, c in (("train_loss", ORANGE), ("val_loss", BLUE)): v = np.array([[r[q] for r in h["hist"]] for h in H[k]]); a.plot(v.mean(0), color=c, lw=1.8, label=q.replace("_", " ")); a.fill_between(range(v.shape[1]), v.min(0), v.max(0), color=c, alpha=.15, lw=0)
    a.set_title(k + " model", fontsize=9.5); a.set_xlabel("Epoch"); a.set_ylabel("Loss"); a.legend(fontsize=8)
f.tight_layout(); save(f, "figS1_training"); print(json.dumps(N, indent=0)[:6000])
