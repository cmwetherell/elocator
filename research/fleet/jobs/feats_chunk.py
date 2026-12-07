"""Fleet chunk: board-only feats_v3 for one file of FENs (one per line) -> float16 .npy (+ names)."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gbm_search"))
import feats_v3
src, out = sys.argv[1], Path(sys.argv[2])
fens = [l.strip() for l in open(src) if l.strip()]
t0 = time.time()
F = np.array([feats_v3.feats(f) for f in fens], dtype=np.float32)
np.save(out / "feats.npy", F.astype(np.float16))
json.dump(dict(n=len(fens), secs=time.time() - t0, names=feats_v3.NAMES, src=Path(src).name), open(out / "meta.json", "w"))
print(f"{len(fens)} positions in {time.time()-t0:.0f}s")
