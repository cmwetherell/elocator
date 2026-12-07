"""Fixed random subset of the March games: those with random rank < N (seed 0, the same ranking that
extract_board_feats.py processes first). Writes cache/sub<N>_{moves.npz,games.pkl,fens.txt}; moves keep
`pos_global` so board features come from the shared store.

    python3 research/elo_v2/make_subset.py 150000
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE
from extract_board_feats import game_rank


def main(n):
    prefix = f"sub{n // 1000}k_"
    M = dict(np.load(CACHE / "moves.npz")); G = pd.read_pickle(CACHE / "games.pkl")
    rank = game_rank(len(G))
    keep_g = rank < n
    m = keep_g[M["g"]]
    S = {k: v[m] for k, v in M.items()}
    uniq, first = np.unique(S["pos"], return_index=True)
    o = np.argsort(first)                      # local ids in order of first appearance
    loc = np.empty(len(uniq), np.int64); loc[o] = np.arange(len(uniq))
    S["pos_global"] = S["pos"].copy()
    S["pos"] = loc[np.searchsorted(uniq, S["pos"])].astype(np.int32)
    gl = uniq[o]
    fens = open(CACHE / "fens.txt").read().splitlines()
    with open(CACHE / f"{prefix}fens.txt", "w") as f:
        f.write("\n".join(fens[i] for i in gl) + "\n")
    np.savez(CACHE / f"{prefix}moves.npz", **S)
    G[keep_g].reset_index(drop=True).to_pickle(CACHE / f"{prefix}games.pkl")
    print(f"{prefix}: {keep_g.sum():,} games, {m.sum():,} moves, {len(uniq):,} positions")


if __name__ == "__main__":
    main(int(sys.argv[1]))
