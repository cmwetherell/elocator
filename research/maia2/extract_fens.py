"""Maia-2 features (same 53 columns as extract.py, same PCA) for an arbitrary list of FENs.
Usage: research/maia2/.venv/bin/python research/maia2/extract_fens.py FENS.txt OUTDIR"""
import sys, time, math
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract as X
def main():
    src, outdir = sys.argv[1], Path(sys.argv[2]); outdir.mkdir(parents=True, exist_ok=True)
    fens = [l.strip() for l in open(src) if l.strip()]
    dev = X.device(); m = X.load_model(dev)
    z = np.load(X.OUT / "pca.npz"); pca = (torch.from_numpy(z["mu"]).to(dev), torch.from_numpy(z["W"]).to(dev))
    chunk = 65536; n = math.ceil(len(fens) / chunk); t_all = time.time()
    for c in range(n):
        f = outdir / f"part_{c:04d}.npy"
        if f.exists(): continue
        parts = []; t0 = time.time()
        for xs, L in X.loader(fens[c * chunk:(c + 1) * chunk], nwork=3):
            F, _ = X.batch_features(m, xs.to(dev), L.to(dev), pca); parts.append(F)
        np.save(str(f) + ".tmp.npy", np.concatenate(parts)); Path(str(f) + ".tmp.npy").rename(f)
        print(f"chunk {c+1}/{n} in {time.time()-t0:.0f}s (elapsed {(time.time()-t_all)/60:.1f} min)", flush=True)
    F = np.concatenate([np.load(outdir / f"part_{c:04d}.npy") for c in range(n)]); np.save(outdir / "maia2_feats.npy", F)
    print("wrote", F.shape, "nan:", int(np.isnan(F).sum()))


if __name__ == "__main__":
    main()
