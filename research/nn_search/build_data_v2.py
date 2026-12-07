"""Dataset v2 inputs for the NN (EXP-20261207-sf19-relabel-nn). Same code paths as v1: encode.enc and
feats_v2.feats minus fullmove. Rows 0..1,182,285 = the v1 arrays (data/enc.npz, data/feats42.npy) unchanged;
rows 1,182,286.. = the 829,129 new positions in the order of research/gbm_search/out/aug_sf19_full.npz['idx']
(0-based line numbers in research/fleet/staging/sf19v2_fens.txt).
Rows 2,011,415..2,023,414 = the 12,000 opening positions (plies 0-3) of research/fleet/staging/open_fens.txt in line
order, appended by `append_open` (lead, 2026-12-06) and checked by `verify_open`.
Writes data_v2/enc.npz, data_v2/feats42.npy, data_v2/new_fens.txt, data_v2/open_fens.txt. Labels/split (y.npy, split_v2.npz) are added
later from research/harness/split_v2.npz by `python3 build_data_v2.py labels`.
"""
import sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

D = Path(__file__).resolve().parent; R = D.parent; OUT = D / "data_v2"
sys.path.insert(0, str(D)); sys.path.insert(0, str(R / "revision_2026-12"))
import encode, feats_v2  # noqa: E402
N_OLD = 1_182_286
N_V2A = N_OLD + 829_129   # before the opening supplement
N_ALL = N_V2A + 12_000    # after it
KEYS = ["sq", "att", "leg", "meta"]


def new_fens():
    idx = np.load(R / "gbm_search/out/aug_sf19_full.npz")["idx"]
    lines = (R / "fleet/staging/sf19v2_fens.txt").read_text().splitlines()
    return [lines[i].strip() for i in idx]


def _chunk(fens):
    e = [encode.enc(f) for f in fens]
    f42 = np.array([feats_v2.feats(f)[1:] for f in fens], np.float32)  # drop fullmove (index 0)
    return tuple(np.stack([x[k] for x in e]) for k in range(4)) + (f42,)


def build():
    OUT.mkdir(exist_ok=True)
    fens = new_fens(); assert len(fens) == 829_129
    (OUT / "new_fens.txt").write_text("\n".join(fens) + "\n")
    t0 = time.time()
    with Pool(4) as pool:
        parts = pool.map(_chunk, [fens[i:i + 5000] for i in range(0, len(fens), 5000)])
    new = [np.concatenate([p[k] for p in parts]) for k in range(5)]
    print(f"encoded {len(fens)} new positions in {time.time()-t0:.0f}s", flush=True)
    old = np.load(D / "data/enc.npz")
    arrs = {k: np.concatenate([old[k], new[i]]) for i, k in enumerate(["sq", "att", "leg", "meta"])}
    np.savez(OUT / "enc.npz", **arrs)
    f_old = np.load(D / "data/feats42.npy")
    np.save(OUT / "feats42.npy", np.concatenate([f_old, new[4]]))
    print({k: v.shape for k, v in arrs.items()}, "feats", len(f_old) + len(new[4]), flush=True)


def verify(n_spot=2000):
    z = np.load(OUT / "enc.npz"); old = np.load(D / "data/enc.npz")
    for k in ["sq", "att", "leg", "meta"]:
        assert np.array_equal(z[k][:N_OLD], old[k]), k
    f = np.load(OUT / "feats42.npy", mmap_mode="r"); assert np.array_equal(np.asarray(f[:N_OLD]), np.load(D / "data/feats42.npy"))
    print("rows 0..1,182,285 identical to v1 arrays", flush=True)
    # spot check new rows against infer.py's encoding path (Scorer.features), random rows, seed 0
    import torch, infer
    fens = (OUT / "new_fens.txt").read_text().splitlines()
    rows = np.sort(np.random.default_rng(0).choice(len(fens), n_spot, replace=False))
    s = infer.Scorer.__new__(infer.Scorer); s.dev = "cpu"; s.mu = np.zeros(42, np.float32); s.sd = np.ones(42, np.float32)
    b = s.features([fens[i] for i in rows]); j = N_OLD + rows
    for name, got, want in [("sq", b.sq, z["sq"][j]), ("att", b.att, z["att"][j]), ("leg", b.leg, z["leg"][j]), ("meta", b.meta, z["meta"][j])]:
        assert np.array_equal(got.numpy(), want), name
    assert np.allclose(b.f.numpy(), np.asarray(f[j]), atol=0, rtol=0), "feats42"
    print(f"spot check: {n_spot} random new rows match infer.py encoding exactly", flush=True)


def _encode(fens):
    with Pool(4) as pool:
        parts = pool.map(_chunk, [fens[i:i + 2000] for i in range(0, len(fens), 2000)])
    return [np.concatenate([p[k] for p in parts]) for k in range(5)]


def append_open():
    """Append the 12,000 opening rows. The pre-append arrays are kept as *_v2a until verify_open passes."""
    fens = [l.strip() for l in (R / "fleet/staging/open_fens.txt").read_text().splitlines()]
    assert len(fens) == 12_000
    z = np.load(OUT / "enc.npz"); assert len(z["sq"]) == N_V2A, "already appended?"
    (OUT / "open_fens.txt").write_text("\n".join(fens) + "\n")
    t0 = time.time(); new = _encode(fens); print(f"encoded {len(fens)} opening positions in {time.time()-t0:.0f}s", flush=True)
    arrs = {k: np.concatenate([z[k], new[i]]) for i, k in enumerate(KEYS)}; del z
    (OUT / "enc.npz").rename(OUT / "enc_v2a.npz"); (OUT / "feats42.npy").rename(OUT / "feats42_v2a.npy")
    np.savez(OUT / "enc.npz", **arrs)
    np.save(OUT / "feats42.npy", np.concatenate([np.load(OUT / "feats42_v2a.npy"), new[4]]))
    print({k: v.shape for k, v in arrs.items()}, flush=True)


def verify_open():
    z = np.load(OUT / "enc.npz"); old = np.load(OUT / "enc_v2a.npz")
    f = np.load(OUT / "feats42.npy"); fo = np.load(OUT / "feats42_v2a.npy")
    assert len(f) == N_ALL and all(len(z[k]) == N_ALL for k in KEYS)
    for k in KEYS:
        assert np.array_equal(z[k][:N_V2A], old[k]), k
    assert np.array_equal(f[:N_V2A], fo)
    print("rows 0..2,011,414 identical to the pre-append arrays", flush=True)
    import infer
    fens = (OUT / "open_fens.txt").read_text().splitlines(); j = N_V2A + np.arange(len(fens))
    s = infer.Scorer.__new__(infer.Scorer); s.dev = "cpu"; s.mu = np.zeros(42, np.float32); s.sd = np.ones(42, np.float32)
    b = s.features(fens)
    for name, got, want in [("sq", b.sq, z["sq"][j]), ("att", b.att, z["att"][j]), ("leg", b.leg, z["leg"][j]), ("meta", b.meta, z["meta"][j])]:
        assert np.array_equal(got.numpy(), want), name
    assert np.array_equal(b.f.numpy(), f[j]), "feats42"
    print(f"all {len(fens)} opening rows match infer.py encoding exactly", flush=True)
    (OUT / "enc_v2a.npz").unlink(); (OUT / "feats42_v2a.npy").unlink()


def labels():
    s = np.load(R / "harness/split_v2.npz"); y = s["y"]
    assert len(y) == N_ALL, len(y)
    w = s["w"].astype(np.float32); assert len(w) == N_ALL and (w > 0).all(), "w: dedup group size per row"
    v1 = np.load(R / "harness/split_v1.npz")
    assert np.array_equal(s["val"], v1["val"]) and np.array_equal(s["test"], v1["test"])
    # dedup (lead, 2026-12-06): index only through split_v2 train/val/test; never assume rows N_OLD.. are train
    tr = s["train"]; ev = np.concatenate([s["val"], s["test"]])
    assert len(np.intersect1d(tr, ev)) == 0 and len(np.unique(tr)) == len(tr)
    assert np.isfinite(y[np.concatenate([tr, ev])]).all()
    np.save(OUT / "y.npy", y.astype(np.float32))
    np.savez(OUT / "split_v2.npz", train=s["train"], val=s["val"], test=s["test"], w=w)
    f = np.load(OUT / "feats42.npy")[s["train"]]
    np.savez(OUT / "feats42_norm.npz", mu=f.mean(0), sd=f.std(0) + 1e-6)
    yt = y[tr]
    print(f"labels: n={len(y)} train={len(tr)} (new rows in train: {(tr >= N_OLD).sum()}) "
          f"train mean={yt.mean():.3f} frac<0.1={(yt < 0.1).mean():.3f} | w[train]: sum={w[tr].sum():.0f} max={w[tr].max():.0f} "
          f"n(w>1)={(w[tr] > 1).sum()} new open rows in train={(tr >= N_V2A).sum()}")


if __name__ == "__main__":
    {"build": build, "verify": verify, "append_open": append_open, "verify_open": verify_open,
     "labels": labels}[sys.argv[1]]()
