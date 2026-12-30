"""Step 1. Build compact two-lead (I, II) arrays (100 Hz, 10 s) from the original archives.

Usage: python 01_prepare_data.py ptbxl | chapman | noise
Reads the zip files in place (nothing is extracted to disk).
"""
import ast, io, re, sys, zipfile
import numpy as np, pandas as pd
from scipy.signal import resample_poly
from common import RAW, PROC

ABN_RHYTHM = {"AFIB", "AFLT", "SVTAC", "PSVT", "SVARR", "BIGU", "TRIGU", "PACE"}
# SNOMED-CT codes that describe sinus rhythm variants only
SINUS = {"426783006", "426177001", "427084000", "427393009"}


def ptbxl():
    z = zipfile.ZipFile(RAW / "ptb-xl-1.0.3.zip")
    root = z.namelist()[0].split("/")[0] + "/"
    db = pd.read_csv(io.BytesIO(z.read(root + "ptbxl_database.csv")), index_col="ecg_id")
    st = pd.read_csv(io.BytesIO(z.read(root + "scp_statements.csv")), index_col=0)
    sup = st[st.diagnostic == 1].diagnostic_class.to_dict()
    y, multi = [], []
    for s in db.scp_codes:
        codes = set(ast.literal_eval(s))
        classes = {sup[c] for c in codes if c in sup}
        abn = bool(classes - {"NORM"}) or bool(codes & ABN_RHYTHM)
        y.append(1 if abn else (0 if "NORM" in classes else -1))
        multi.append("|".join(sorted((classes - {"NORM"}) | ({"RHY"} if codes & ABN_RHYTHM else set()))))
    X = np.empty((len(db), 2, 1000), np.float32)
    for i, f in enumerate(db.filename_lr):
        X[i] = np.frombuffer(z.read(root + f + ".dat"), "<i2").reshape(1000, 12)[:, :2].T / 1000.0
    y = np.array(y, np.int8)
    np.savez(PROC / "ptbxl.npz", X=X, y=y, patient=db.patient_id.to_numpy(np.int64),
             fold=db.strat_fold.to_numpy(np.int8), age=db.age.to_numpy(np.float32),
             sex=db.sex.to_numpy(np.int8), cls=np.array(multi), ecg_id=db.index.to_numpy())
    print("ptbxl", X.shape, {k: int((y == k).sum()) for k in (-1, 0, 1)}, "patients", db.patient_id.nunique())


def chapman():
    z = zipfile.ZipFile(RAW / "ecg-arrhythmia-1.0.0.zip")
    heas = sorted(n for n in z.namelist() if n.endswith(".hea") and "WFDBRecords" in n)
    X, y, names, bad = [], [], [], {"unreadable": 0, "length": 0, "nan_or_flat": 0, "no_dx": 0}
    for h in heas:
        try:
            t = z.read(h).decode("latin1")
            m = re.search(r"#\s*Dx:\s*([\d,\s]+)", t)
            lines = t.splitlines()
            nsig, fs, n = (int(float(v)) for v in lines[0].split()[1:4])
            assert lines[1].split()[-1] == "I" and lines[2].split()[-1] == "II"
            gain = float(re.match(r"[\d.]+", lines[1].split()[2]).group())
            raw = z.read(h[:-4] + ".mat")          # MATLAB v4 int16 matrix, 24-byte header
        except Exception:
            bad["unreadable"] += 1; continue
        if not m or not m.group(1).strip():
            bad["no_dx"] += 1; continue
        if n != 5000 or fs != 500 or len(raw) < 24 + 2 * nsig * n:
            bad["length"] += 1; continue
        x = np.frombuffer(raw[-2 * nsig * n:], "<i2").reshape(n, nsig)[:, :2].T.astype(np.float32)
        if (x == -32768).any() or x.std(1).min() < 1:
            bad["nan_or_flat"] += 1; continue
        X.append(resample_poly(x / gain, 1, 5, axis=1).astype(np.float32))
        dx = {c.strip() for c in m.group(1).split(",") if c.strip()}
        y.append(0 if dx <= SINUS else 1); names.append(h.split("/")[-1][:-4])
    X = np.stack(X); y = np.array(y, np.int8)
    np.savez(PROC / "chapman.npz", X=X, y=y, name=np.array(names))
    print("chapman", X.shape, "headers", len(heas), "excluded", bad, {k: int((y == k).sum()) for k in (0, 1)})


def noise():
    """NSTDB: WFDB format 212, two channels, 360 Hz, 30 min -> 100 Hz."""
    out = {}
    for n in ("em", "bw", "ma"):
        head = (RAW / f"{n}.hea").read_text().splitlines()
        assert head[0].split()[1:3] == ["2", "360"], head[0]
        assert head[1].split()[1] == "212"
        b = np.frombuffer((RAW / f"{n}.dat").read_bytes(), np.uint8).astype(np.int32)
        b = b[: len(b) // 3 * 3].reshape(-1, 3)
        a0 = b[:, 0] | ((b[:, 1] & 0x0F) << 8); a1 = b[:, 2] | ((b[:, 1] & 0xF0) << 4)
        s = np.stack([a0, a1]); s = np.where(s > 2047, s - 4096, s).astype(np.float64) / 200.0
        out[n] = np.stack([resample_poly(c - c.mean(), 5, 18) for c in s]).astype(np.float32)
        print(n, out[n].shape, out[n].std(1))
    np.savez(PROC / "noise.npz", **out)


if __name__ == "__main__":
    {"ptbxl": ptbxl, "chapman": chapman, "noise": noise}[sys.argv[1]]()
