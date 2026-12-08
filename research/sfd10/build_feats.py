"""EXP-20261207-sfd10: per-row Stockfish features from the fleet output (research/fleet/out/sfd10/cNNNNN/sfd10.jsonl, unique-board order)
-> research/sfd10/sf_feats.npy (2,023,415 rows) + names. Win% uses Eq. 1 (Elo curve); cp clipped to +-1500; mate flags kept separately."""
import json, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; O = Path(__file__).parent
W = lambda cp: 50 + 50 * (2 / (1 + 10 ** (-np.clip(cp, -1e5, 1e5) / 400)) - 1)
recs = []
for c in range(496):
    recs += [json.loads(l) for l in open(R / f"research/fleet/out/sfd10/c{c:05d}/sfd10.jsonl")]
n_u = sum(1 for _ in open(O / "unique_fens.txt")); assert len(recs) == n_u, (len(recs), n_u)
names, cols = [], []
st = np.array([np.nan if r.get("static") is None else r["static"] for r in recs], float)
cols += [np.clip(st, -1500, 1500), W(st), np.abs(W(st) - 50), np.isnan(st).astype(float)]
names += ["sf_static_cp", "sf_static_win", "sf_static_decided", "sf_static_none"]
for d in (6, 8, 10):
    cp = np.full((n_u, 3), np.nan)
    for i, r in enumerate(recs):
        v = r.get(f"d{d}", {}).get("cp", [])
        cp[i, :len(v)] = v
    w = W(cp); nl = (~np.isnan(cp)).sum(1)
    g12 = np.where(nl >= 2, w[:, 0] - w[:, 1], 0.0); g13 = np.where(nl >= 3, w[:, 0] - w[:, 2], g12)
    cpc = np.clip(cp, -1500, 1500)
    cols += [cpc[:, 0], w[:, 0], np.abs(w[:, 0] - 50), (cp[:, 0] > 50000).astype(float), (cp[:, 0] < -50000).astype(float),
             g12, g13, np.where(nl >= 2, cpc[:, 0] - cpc[:, 1], 0.0), nl.astype(float)]
    names += [f"sf_d{d}_{k}" for k in ("cp", "win", "decided", "mate_for", "mate_against", "gap12", "gap13", "gap12_cp", "nlines")]
U = np.stack(cols, 1).astype(np.float32)
row2u = np.load(O / "row2u.npy"); X = U[row2u]
np.save(O / "sf_feats.npy", X); json.dump(names, open(O / "sf_feats.names.json", "w"))
print(X.shape, "nan share per col:", dict(zip(names, np.isnan(X).mean(0).round(4))))
