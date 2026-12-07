"""feats_v2 for the distinct Lichess positions (cache/fens.txt), in an anytime order.

Games get a fixed random rank (seed 0). Each position's priority is the smallest rank of the games containing
it; positions are processed in priority order in chunks of 250K. After any number of chunks, every game whose
rank is below the covered priority is fully featurized, so a fixed random subset of games is always complete
(see `covered_games`). Resumable: finished chunks are kept in cache/feats_v2_lichess/.

    python3 research/elo_v2/extract_board_feats.py [--workers 4] [--max-rank N]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, N_WORKERS

STORE = CACHE / "feats_v2_lichess"
CH = 250_000


def game_rank(n_games, seed=0):
    r = np.empty(n_games, np.int64)
    r[np.random.default_rng(seed).permutation(n_games)] = np.arange(n_games)
    return r


def priorities():
    M = np.load(CACHE / "moves.npz")
    g, pos = M["g"], M["pos"]
    rank = game_rank(int(g.max()) + 1)
    pr = np.full(int(pos.max()) + 1, np.iinfo(np.int64).max)
    np.minimum.at(pr, pos, rank[g])
    return pr, rank


def order():
    p = CACHE / "board_feats_order.npz"
    if p.exists():
        z = np.load(p); return z["order"], z["pr"]
    pr, _ = priorities()
    o = np.argsort(pr, kind="stable")
    np.savez(p, order=o, pr=pr)
    return o, pr


def load_store():
    """Return (pos ids, feats) for all finished chunks."""
    ids, F = [], []
    for f in sorted(STORE.glob("chunk_*.npz")):
        z = np.load(f); ids.append(z["pos"]); F.append(z["F"])
    if not ids:
        return np.zeros(0, np.int64), np.zeros((0, 43), np.int16)
    return np.concatenate(ids), np.concatenate(F)


def covered_rank():
    """Largest R such that every game with random rank < R is fully featurized."""
    o, pr = order()
    n_done = sum(len(np.load(f)["pos"]) for f in STORE.glob("chunk_*.npz"))
    if n_done >= len(o):
        return int(pr.max()) + 1
    return int(pr[o[n_done]])  # first unprocessed position's priority: all smaller ranks are covered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=N_WORKERS)
    ap.add_argument("--max-rank", type=int, default=None, help="stop once games with rank < N are covered")
    a = ap.parse_args()
    import featstore as FS
    STORE.mkdir(exist_ok=True)
    o, pr = order()
    fens = open(CACHE / "fens.txt").read().splitlines()
    t0 = time.time()
    for k, s in enumerate(range(0, len(o), CH)):
        f = STORE / f"chunk_{k:04d}.npz"
        if f.exists():
            continue
        ids = o[s:s + CH]
        if a.max_rank is not None and pr[ids[0]] >= a.max_rank:
            break
        F = FS.compute(FS.feats_v2.NAMES, [fens[i] for i in ids], workers=a.workers).astype(np.int16)
        np.savez(f, pos=ids, F=F)
        print(f"chunk {k}: {min(s + CH, len(o)):,}/{len(o):,} positions; games covered (rank <) "
              f"{int(pr[o[s + CH]]) if s + CH < len(o) else 'all'} ({time.time() - t0:.0f}s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
