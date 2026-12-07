"""Dataset v2 (EXP-20261207-sf19-relabel): Stockfish 19 labels for every row, 829,129 new positions appended, deduplicated.

Row layout (unchanged by dedup, so feature/encoding arrays built for it stay valid):
  rows 0..n1-1: data/eval_d20_t10s/train_dedup_final.jsonl (labels from fleet jobs sf19-relabel-all + sf19-testrel;
                rows whose game could not be replayed keep their original label);
  rows n1..n2-1: research/gbm_search/out/aug_sf19_full.npz order (idx = line of research/fleet/staging/sf19v2_fens.txt);
  rows n2..   : opening supplement, research/fleet/staging/open_fens.txt order (12,000 positions at plies 0-3; fleet job
                sf19-open). The original sampler started at ply 4, so the first plies were never seen in training.
Dedup on the board-only key (placement, side to move, castling, en passant; move counters ignored):
  * val and test = split_v1 exactly (so every model's preds stay aligned);
  * train drops every row whose key occurs in val or test (removes the board-only leakage in split_v1);
  * remaining train rows sharing a key collapse to one row (lowest row index) whose label is the mean SF19 loss
    over the group (several human moves in the same position = a less noisy estimate of expected loss) and whose
    training weight `w` is the group size (so a position played in many games counts as often as it was played).
Writes split_v2.npz: train, val, test, y (y of a kept train row = group mean), w (training weight = group size), y_single
(each row's own label), y_v1, n1, n2, new_idx, relabeled."""
import json, glob
from collections import defaultdict
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[1]
key = lambda f: " ".join(f.split()[:4])
v1 = np.load(H / "split_v1.npz"); y1 = v1["y"]; n1 = len(y1)
y = y1.astype(np.float64).copy(); got = np.zeros(n1, bool)
for job in ("sf19-testrel", "sf19-relabel-all"):
    for f in glob.glob(str(R / f"research/fleet/out/{job}/c*/labels.jsonl")):
        for l in open(f):
            r = json.loads(l); i = r["row"]
            assert abs(r["old_acc"] - y1[i]) < 1e-3, (job, i)
            if not got[i]: y[i] = r["acc_elo"]; got[i] = True
print(f"relabeled {got.sum()} of {n1}; kept original label for {(~got).sum()}")
z = np.load(R / "research/gbm_search/out/aug_sf19_full.npz"); ya = z["y"].astype(np.float64)
lines = open(R / "research/fleet/staging/sf19v2_fens.txt").read().split("\n")
opn = {}
for f in glob.glob(str(R / "research/fleet/out/sf19-open/c*/labels.jsonl")):
    for l in open(f):
        r = json.loads(l); opn[r["open_row"]] = r
ofens = [l for l in open(R / "research/fleet/staging/open_fens.txt").read().split("\n") if l]
assert len(opn) == len(ofens) and all(opn[i]["fen"] == ofens[i] for i in range(len(ofens))), "opening labels incomplete"
yo = np.array([opn[i]["acc_elo"] for i in range(len(ofens))])
keys = ([key(json.loads(l)["fen"]) for l in open(R / "data/eval_d20_t10s/train_dedup_final.jsonl")] + [key(lines[i]) for i in z["idx"]]
        + [key(f) for f in ofens])
n2 = n1 + len(ya); ysingle = np.concatenate([y, ya, yo]); N = len(ysingle); assert len(keys) == N
held = {keys[i] for i in np.concatenate([v1["val"], v1["test"]])}
cand = [i for i in list(v1["train"]) + list(range(n1, N)) if keys[i] not in held]
groups = defaultdict(list)
for i in cand: groups[keys[i]].append(i)
ytrain = ysingle.copy(); gsize = np.ones(N, np.int32); train = []
for k, g in groups.items():
    i0 = min(g); train.append(i0); ytrain[i0] = ysingle[g].mean(); gsize[i0] = len(g)
train = np.array(sorted(train))
n_tr_in = len(v1["train"]) + (N - n1)
print(f"opening rows: {N - n2}, in val/test: {sum(keys[i] in held for i in range(n2, N))}, kept train rows: {sum(i >= n2 for i in train)}")
np.savez(H / "split_v2.npz", train=train, val=v1["val"], test=v1["test"], y=ytrain, w=gsize.astype(np.float64), y_single=ysingle,
         y_v1=y1, n1=n1, n2=n2, new_idx=z["idx"], relabeled=got)
print(f"train candidates {n_tr_in}: dropped {n_tr_in - len(cand)} rows whose position is in val/test, "
      f"collapsed {len(cand) - len(train)} duplicate rows -> {len(train)} train rows ({(gsize[train] > 1).sum()} with averaged labels)")
print(f"split_v2: rows {N}, train {len(train)}, val {len(v1['val'])}, test {len(v1['test'])}; mean SF19 label old rows {y.mean():.3f} "
      f"(v1 labels {y1.mean():.3f}), new rows {ya.mean():.3f}")
