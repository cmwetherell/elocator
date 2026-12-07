"""feats_v3 for a FEN list (one per line) -> float32 .npy, multiprocessing. Usage: feats_v3_fens.py FENS OUT.npy NPROC"""
import sys, numpy as np
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats_v3
if __name__ == "__main__":
    fens = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    with Pool(int(sys.argv[3])) as p: F = np.array(p.map(feats_v3.feats, fens, chunksize=2000), dtype=np.float32)
    np.save(sys.argv[2], F); print(F.shape)
