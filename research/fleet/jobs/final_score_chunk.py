"""Fleet chunk: score one file of FENs (one per line, already normalized) with the deployed final model
(src/elocator/v2 Scorer, single thread, one Stockfish process at $ELOCATOR_STOCKFISH). Writes float32 arrays: expected_loss, blend, nn, gbm_1, gbm_2 and a
'live' mask (positions with no legal move get NaN)."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/opt/el/final/src")
import chess, torch
torch.set_num_threads(1)
from elocator.v2.scorer import Scorer
src, out = sys.argv[1], Path(sys.argv[2])
fens = [l.rstrip("\n") for l in open(src)]
t0 = time.time()
s = Scorer(model_dir="/opt/el/final/src/elocator/api/model/v2", threads=1, batch_size=512, sf_procs=1)
live = np.array([any(True for _ in chess.Board(f).legal_moves) for f in fens])
idx = np.where(live)[0]
res = {k: np.full(len(fens), np.nan, np.float32) for k in ("expected_loss", "blend", "nn", "gbm_1", "gbm_2")}
for i in range(0, len(idx), 2048):
    j = idx[i:i + 2048]; c = s.components([fens[k] for k in j])
    for k in ("expected_loss", "blend", "nn"): res[k][j] = c[k]
    res["gbm_1"][j] = c["gbms"][:, 0]; res["gbm_2"][j] = c["gbms"][:, 1]
np.savez(out / "scores.npz", live=live, **res)
(out / "meta.txt").write_text(f"{len(fens)} {time.time()-t0:.1f}\n")
print(f"{len(fens)} positions in {time.time()-t0:.0f}s")
