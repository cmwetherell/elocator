"""EXP-20261207-sfd10: FEN for every row of the 2,023,415-row feature matrix (feats_v3m_v2 order):
rows 0..1,182,285 = data/eval_d20_t10s/train_dedup_final.jsonl lines; then the 829,129 new rows = sf19v2_fens.txt lines aug.idx;
then the 12,000 opening rows = open_fens.txt. Writes all_fens.txt (one per row), unique board keys (first 4 FEN fields) in
unique_fens.txt and row->unique index in row2u.npy, and chunk files for the fleet."""
import json, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; O = Path(__file__).parent
orig = [json.loads(l)["fen"] for l in open(R / "data/eval_d20_t10s/train_dedup_final.jsonl")]
v2 = open(R / "research/fleet/staging/sf19v2_fens.txt").read().split("\n")
idx = np.load(R / "research/gbm_search/out/aug_sf19_full.npz")["idx"]
new = [v2[i] for i in idx]
op = [l.rstrip("\n") for l in open(R / "research/fleet/staging/open_fens.txt")]
fens = orig + new + op; assert len(fens) == 2023415, len(fens)
key = lambda f: " ".join(f.split()[:4])
u = {}; row2u = np.empty(len(fens), np.int64); ufen = []
for i, f in enumerate(fens):
    k = key(f)
    if k not in u: u[k] = len(ufen); ufen.append(k + " 0 1")
    row2u[i] = u[k]
open(O / "all_fens.txt", "w").write("\n".join(fens) + "\n"); open(O / "unique_fens.txt", "w").write("\n".join(ufen) + "\n")
np.save(O / "row2u.npy", row2u)
C = O / "chunks"; C.mkdir(exist_ok=True); per = 4000
for c in range(0, len(ufen), per): open(C / f"chunk_{c // per:05d}.txt", "w").write("\n".join(ufen[c:c + per]) + "\n")
print(len(fens), "rows,", len(ufen), "unique boards,", (len(ufen) + per - 1) // per, "chunks")
