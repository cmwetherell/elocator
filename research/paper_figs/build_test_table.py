"""Test-split table for the descriptive analyses: one row per test position (split_v2 order) with fen, played move,
ply, Stockfish 19 cp before/after, label, the final model's calibrated expected loss, the 127 board + Maia-2 features and
the 31 Stockfish search features (depth-10 MultiPV-3 search and static eval of the position; research/sfd10).
Writes research/paper_figs/out/test_table.npz."""
import glob, json, sys
from pathlib import Path
import numpy as np
from sklearn.isotonic import IsotonicRegression
R = Path(__file__).resolve().parents[2]
z = np.load(R / "research/harness/split_v2.npz"); va, te, y = z["val"], z["test"], z["y"]
pos = {int(i): k for k, i in enumerate(te)}
fen = [None] * len(te); mv = [None] * len(te); ply = np.full(len(te), -1); cb = np.full(len(te), np.nan); ca = np.full(len(te), np.nan)
for job in ("sf19-relabel-all", "sf19-testrel"):
    for f in glob.glob(str(R / f"research/fleet/out/{job}/c*/labels.jsonl")):
        for l in open(f):
            r = json.loads(l); k = pos.get(r["row"])
            if k is None or fen[k] is not None: continue
            fen[k], mv[k], ply[k], cb[k], ca[k] = r["fen"], r["move"], r["ply"], r["cp_before"], r["cp_after"]
assert all(f is not None for f in fen), sum(f is None for f in fen)
FINAL = sys.argv[1] if len(sys.argv) > 1 else "final_ctl"
p = np.load(R / f"research/harness/preds/{FINAL}.npz")
el = IsotonicRegression(out_of_bounds="clip", y_min=0.05).fit(p["val"], y[va]).predict(p["test"])
F = np.load(R / "research/gbm_search/out/feats_v3m_v2.npy", mmap_mode="r"); names = json.load(open(R / "research/gbm_search/out/feats_v3m_v2.names.json"))
SF = np.load(R / "research/sfd10/sf_feats.npy", mmap_mode="r"); names = names + json.load(open(R / "research/sfd10/sf_feats.names.json"))
np.savez_compressed(R / "research/paper_figs/out/test_table.npz", fen=np.array(fen), move=np.array(mv), ply=ply, cp_before=cb, cp_after=ca,
                    y=y[te], pred=el, raw=p["test"], final=FINAL, X=np.concatenate([np.asarray(F[te], np.float32), np.asarray(SF[te], np.float32)], 1), names=np.array(names), row=te)
print(len(te), "rows; pred mean", el.mean().round(3), "y mean", y[te].mean().round(3), "ply range", ply.min(), ply.max())
