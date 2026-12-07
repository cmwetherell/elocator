"""Board-feature matrices for feature-based scorers (board_gbm, gbm:<model file>).

Two feature families, both board-only (no move counters):
  v2  research/revision_2026-12/feats_v2.py (43 columns incl. `fullmove`, which scorers may not use)
  v3  research/gbm_search/feats_v3.py (74 columns = v2 minus fullmove, same order, + 32 more)

Complexity data (1.18M D20 positions): cached matrices, rows in dataset order.
Lichess March positions (cache/fens.txt, 23,065,827 distinct, first-seen order), in order of preference:
  1. the full feats_v3 matrix from the fleet job `lichess-feats-v3` (float16): set ELO_V2_LICHESS_FEATS or pass
     --lichess-feats to run_all.py. A single .npy, or a directory of chunk files (*.npy, searched recursively,
     concatenated in path order; a sibling meta.json with "src" orders chunks when present).
  2. the partial feats_v2 store written by extract_board_feats.py (fixed random game subset; see make_subset.py)
Other Lichess caches (e.g. the temporal holdout) are computed here with the family's feats() function.
"""
import json, os, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, CACHE, FEATS_V2, N_WORKERS

sys.path.insert(0, str(ROOT / "research/revision_2026-12"))
sys.path.insert(0, str(ROOT / "research/gbm_search"))
import feats_v2  # noqa: E402

FAMILIES = {
    "v2": dict(names=feats_v2.NAMES, cx=FEATS_V2, module="feats_v2"),
    "v3": dict(names=None, cx=ROOT / "research/gbm_search/out/feats_v3.npy", module="feats_v3"),
}
LICHESS_FEATS = os.environ.get("ELO_V2_LICHESS_FEATS")   # path to the fleet feats_v3 matrix (see docstring)


def names(fam):
    if FAMILIES[fam]["names"] is None:
        import feats_v3
        FAMILIES[fam]["names"] = feats_v3.NAMES
    return FAMILIES[fam]["names"]


def family_for(cols):
    for fam in ("v2", "v3"):
        if all(c in names(fam) for c in cols):
            return fam
    raise ValueError(f"features not in feats_v2/feats_v3: {[c for c in cols if c not in names('v3')][:5]}")


def cx_matrix(cols, idx):
    """Complexity-data rows idx, columns `cols` (float32)."""
    fam = family_for(cols)
    F = np.load(FAMILIES[fam]["cx"], mmap_mode="r")
    j = [names(fam).index(c) for c in cols]
    return np.asarray(F[np.sort(idx)][:, j], np.float32)[np.argsort(np.argsort(idx))]


def _chunk(args):
    module, fens = args
    mod = __import__(module)
    return np.array([mod.feats(f) for f in fens], dtype=np.float32)


def compute(cols, fens, workers=N_WORKERS):
    fam = family_for(cols)
    j = [names(fam).index(c) for c in cols]
    mod = FAMILIES[fam]["module"]
    if len(fens) < 5000:
        return _chunk((mod, fens))[:, j]
    parts = [(mod, fens[i:i + 2000]) for i in range(0, len(fens), 2000)]
    with Pool(workers) as pool:
        return np.concatenate(pool.map(_chunk, parts))[:, j]


def _fleet_files(path):
    p = Path(path)
    if p.is_file():
        return [p]
    files = sorted(p.rglob("*.npy"))
    def key(f):
        m = f.parent / "meta.json"
        return json.load(open(m)).get("src", str(f)) if m.exists() else str(f)
    return sorted(files, key=key)


def march_predict(predict, cols, moves, prefix="", lichess_feats=None, block=1_000_000):
    """predict(X) over the fleet feats_v3 matrix in row blocks (memory-light); returns values per local position,
    or None if the fleet matrix is unavailable / not applicable."""
    src = lichess_feats or LICHESS_FEATS
    if not src or not (prefix == "" or "pos_global" in moves) or not all(c in names("v3") for c in cols):
        return None
    files = _fleet_files(src)
    j = [names("v3").index(c) for c in cols]
    out, t0 = [], time.time()
    for f in files:
        mm = np.load(f, mmap_mode="r")
        for s in range(0, len(mm), block):
            out.append(np.asarray(predict(np.asarray(mm[s:s + block], np.float32)[:, j]), np.float32))
    r = np.concatenate(out)
    if len(r) != 23_065_827:
        raise RuntimeError(f"fleet matrix has {len(r):,} rows, expected 23,065,827")
    print(f"    scored {len(r):,} fleet rows ({time.time() - t0:.0f}s)", flush=True)
    n = int(moves["pos"].max()) + 1
    if prefix == "":
        return r[:n] if len(r) != n else r
    glob = np.empty(n, np.int64); glob[moves["pos"]] = moves["pos_global"]
    return r[glob]


def lichess_matrix(cols, moves, prefix="", fens_path=None, lichess_feats=None):
    """Columns `cols` for every distinct position of the Lichess cache `prefix` (rows = local position ids)."""
    n = int(moves["pos"].max()) + 1
    src = lichess_feats or LICHESS_FEATS
    march = prefix == "" or "pos_global" in moves
    if march:
        glob = np.arange(n)
        if prefix != "":
            glob = np.empty(n, np.int64); glob[moves["pos"]] = moves["pos_global"]
        if src and all(c in names("v3") for c in cols):
            j = [names("v3").index(c) for c in cols]
            parts = [np.load(f, mmap_mode="r")[:, j].astype(np.float32) for f in _fleet_files(src)]
            F = np.concatenate(parts)
            if len(F) != 23_065_827:
                raise RuntimeError(f"fleet matrix has {len(F):,} rows, expected 23,065,827")
            return F[glob]
        if all(c in feats_v2.NAMES for c in cols):
            import extract_board_feats as EB
            ids, F = EB.load_store()
            look = np.full(max(int(glob.max()), int(ids.max()) if len(ids) else 0) + 1, -1, np.int64)
            look[ids] = np.arange(len(ids))
            sel = look[glob]
            if (sel < 0).any():
                raise RuntimeError(f"{(sel < 0).sum():,} positions lack features: pass --lichess-feats (fleet "
                                   "feats_v3 matrix) or use a subset cache from make_subset.py")
            j = [feats_v2.NAMES.index(c) for c in cols]
            return F[sel][:, j].astype(np.float32)
        raise RuntimeError("no Lichess feature source for these columns; pass --lichess-feats")
    # other caches (temporal holdout): compute, chunked and resumable
    d = CACHE / f"{prefix}feats_{family_for(cols)}"; d.mkdir(exist_ok=True)
    fens = open(fens_path or CACHE / f"{prefix}fens.txt").read().splitlines()
    fam = family_for(cols); allc = names(fam) if fam == "v3" else [c for c in names(fam)]
    out, t0, CH = [], time.time(), 250_000
    for k, s in enumerate(range(0, len(fens), CH)):
        p = d / f"chunk_{k:04d}.npy"
        if not p.exists():
            np.save(p, compute(allc, fens[s:s + CH]).astype(np.float32))
            print(f"    [{prefix}] features {min(s + CH, len(fens)):,}/{len(fens):,} ({time.time() - t0:.0f}s)", flush=True)
        out.append(np.load(p))
    F = np.concatenate(out)
    return F[:, [allc.index(c) for c in cols]]
