"""Assemble a fleet scoring job's chunks (efleet collect output: <dir>/cNNNNN/scores.npz, 20,000 rows each, in the order
of fens.txt then oct_fens.txt) into research/elo_v2/cache/<out>.npy (the raw, uncalibrated blend).
Usage: python research/elo_v2/assemble_fleet.py <collected_dir> raw_final_sf_blend_all.npy"""
import sys
from pathlib import Path
import numpy as np
src, out = Path(sys.argv[1]), sys.argv[2]
N = 23_065_827 + 1_073_234; CH = 20_000; n_chunks = -(-N // CH)
r = np.full(N, np.nan, np.float32)
for k in range(n_chunks):
    z = np.load(src / f"c{k:05d}" / "scores.npz"); b = z["blend"]; assert z["live"].all(), k
    assert len(b) == min(CH, N - k * CH), (k, len(b)); r[k * CH:k * CH + len(b)] = b
assert not np.isnan(r).any()
np.save(Path(__file__).parent / "cache" / out, r); print("saved", out, r.shape, float(r.mean()))
