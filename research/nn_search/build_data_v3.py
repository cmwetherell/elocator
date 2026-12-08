"""EXP-20261208-nn-sf: Stockfish 19 search inputs for the NN (nn3_*). Dataset v2 rows/encoding unchanged
(data_v2/enc.npz, feats42.npy, y.npy, split_v2.npz); adds
  data_v2/sf31.npy       research/sfd10/sf_feats.npy copied as is (2,023,415 x 31 float32, raw, NaN where undefined)
  data_v2/sf31_norm.npz  names, fill (per-column NaN fill value), mu, sd (of the filled columns on split_v2 train rows)
Fill rule: NaN occurs only in sf_static_cp / _win / _decided (no static eval when the side to move is in check;
sf_static_none = 1 flags those rows). Filled with the "no information" values cp 0, win 50, decided 0; every other
column has fill 0 (never used). Then x_std = (filled - mu) / sd, appended after the 42 standardized board features
(73 scalar inputs).

  python3 build_data_v3.py build             # sf31.npy + sf31_norm.npz
  python3 build_data_v3.py verify [N]        # row alignment checks on N random rows (default 3000)
"""
import glob, json, shutil, sys
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent; R = D.parent; OUT = D / "data_v2"
SF = R / "sfd10/sf_feats.npy"; NAMES = json.load(open(R / "sfd10/sf_feats.names.json"))
N_OLD, N_ALL = 1_182_286, 2_023_415
FILL = {"sf_static_cp": 0.0, "sf_static_win": 50.0, "sf_static_decided": 0.0}


def fill_vec():
    return np.array([FILL.get(n, 0.0) for n in NAMES], np.float32)


def apply_fill(x, fill):
    x = np.asarray(x, np.float32)
    return np.where(np.isnan(x), fill, x).astype(np.float32)


def build():
    X = np.load(SF); assert X.shape == (N_ALL, 31) and X.dtype == np.float32 and len(NAMES) == 31
    nan_cols = [NAMES[i] for i in np.where(np.isnan(X).any(0))[0]]
    assert set(nan_cols) <= set(FILL), nan_cols
    st = np.isnan(X[:, 0]); assert np.array_equal(st, X[:, 3] == 1) and np.array_equal(st, np.isnan(X[:, 1])) and np.array_equal(st, np.isnan(X[:, 2]))
    tr = np.load(OUT / "split_v2.npz")["train"]
    fill = fill_vec(); Xf = apply_fill(X[tr], fill)
    mu = Xf.astype(np.float64).mean(0).astype(np.float32); sd = (Xf.astype(np.float64).std(0) + 1e-6).astype(np.float32)
    shutil.copy(SF, OUT / "sf31.npy")
    np.savez(OUT / "sf31_norm.npz", names=np.array(NAMES), fill=fill, mu=mu, sd=sd)
    print("NaN columns:", nan_cols, "rows:", int(st.sum()), f"({st.mean():.2%}); train rows {len(tr)}")
    for n, m, s in zip(NAMES, mu, sd):
        print(f"  {n:22s} mu {m:9.3f} sd {s:9.3f}")


def verify(n=3000):
    """(1) all_fens.txt row i -> encode.enc equals data_v2/enc.npz row i (so sf_feats row i, built from all_fens row i, is
    the same position as every NN array row i); (2) for original rows, sf_d10_cp vs the SF19 depth-20 label cp_before
    (fleet job sf19-relabel-all, keyed by row) and its FEN equal to all_fens row."""
    sys.path.insert(0, str(D)); import encode
    rng = np.random.default_rng(0); rows = np.sort(rng.choice(N_ALL, n, replace=False))
    want = set(rows.tolist()); fens = {}
    with open(R / "sfd10/all_fens.txt") as f:
        for i, l in enumerate(f):
            if i in want: fens[i] = l.rstrip("\n")
    z = np.load(OUT / "enc.npz")
    sub = {k: z[k][rows] for k in ["sq", "att", "leg", "meta"]}
    bad = 0
    for j, i in enumerate(rows):
        e = encode.enc(fens[i])
        bad += not all(np.array_equal(e[k], sub[key][j]) for k, key in enumerate(["sq", "att", "leg", "meta"]))
    print(f"(1) enc(all_fens[i]) == data_v2/enc.npz[i]: {n - bad}/{n} rows "
          f"({(rows < N_OLD).sum()} original, {((rows >= N_OLD) & (rows < N_ALL - 12000)).sum()} new, {(rows >= N_ALL - 12000).sum()} opening)")
    X = np.load(SF, mmap_mode="r"); d10 = NAMES.index("sf_d10_cp")
    # (2) every original row with a cp_before label, plus the FEN check on the sampled rows
    cb = np.full(N_OLD, np.nan); fen_ok = fen_bad = 0
    orig = {int(i) for i in rows if i < N_OLD}
    for p in glob.glob(str(R / "fleet/out/sf19-relabel-all/c*/labels.jsonl")):
        for l in open(p):
            r = json.loads(l); i = r["row"]
            if r.get("cp_before") is None or not np.isnan(cb[i]): continue
            cb[i] = r["cp_before"]
            if i in orig:
                same = " ".join(r["fen"].split()[:4]) == " ".join(fens[i].split()[:4]); fen_ok += same; fen_bad += not same
    m = ~np.isnan(cb); x = np.asarray(X[:N_OLD, d10], np.float64)[m]; yb = np.clip(cb[m], -1500, 1500)
    r_all = np.corrcoef(x, yb)[0, 1]
    sign = np.mean(np.sign(x[np.abs(yb) > 100]) == np.sign(yb[np.abs(yb) > 100]))
    # shuffled control: correlation with a misaligned (shifted by one row) label
    r_shift = np.corrcoef(np.asarray(X[:N_OLD - 1, d10], np.float64)[m[1:]], np.clip(cb[1:][m[1:]], -1500, 1500))[0, 1]
    print(f"(2) FEN (board fields) of SF19 label record == all_fens row: {fen_ok}/{fen_ok + fen_bad} sampled original rows")
    print(f"    sf_d10_cp vs SF19 d20 cp_before (both clipped +-1500), {m.sum():,} original rows: pearson {r_all:.4f}; "
          f"sign agreement where |cp_before|>100: {sign:.4f}; control (labels shifted by one row): pearson {r_shift:.4f}")


if __name__ == "__main__":
    {"build": build, "verify": lambda: verify(int(sys.argv[2]) if len(sys.argv) > 2 else 3000)}[sys.argv[1]]()
