"""EXP-20261207-sfd10 arm: gbm2_lr05 recipe (lr 0.05, <= 2500 trees, 255 leaves, min_child 1000, l2 10, colsample 0.8, Tweedie 1.5,
weights, trees by VAL Spearman) on the 127 board+Maia-2 features + a group of Stockfish features.
    ELOCATOR_SPLIT=v2 python3 train_arm.py NAME --sf static|d6|d8|d10|d10_nogap|static_d10 [--threads 4]"""
import argparse, sys, time, json
from pathlib import Path
import numpy as np, lightgbm as lgb
from scipy.stats import spearmanr
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "research/harness")); import harness
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--sf", required=True); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--lr", type=float, default=0.05); ap.add_argument("--n", type=int, default=2500); ap.add_argument("--every", type=int, default=250); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--colsample", type=float, default=0.8)
ap.add_argument("--subset", default="all", help="all | frac0.25 | frac0.5 | orig (original positions only)")
ap.add_argument("--extra", default="", help="queens: add queen state (0 none, 1 one side, 2 both) and material without queens")
ap.add_argument("--sf-only", action="store_true", help="Stockfish columns only (no board or Maia-2 features)")
a = ap.parse_args()
tr, va, te, y = harness.load_split(); w = np.load(harness.SPLIT_EVAL)["w"]; tr = np.sort(tr)
if a.subset.startswith("frac"): tr = np.sort(np.random.default_rng(0).choice(tr, int(round(len(tr) * float(a.subset[4:]))), replace=False))
elif a.subset == "orig": tr = tr[tr < 1_182_286]
F = np.load(R / "research/gbm_search/out/feats_v3m_v2.npy", mmap_mode="r"); S = np.load(Path(__file__).parent / "sf_feats.npy", mmap_mode="r")
SN = json.load(open(Path(__file__).parent / "sf_feats.names.json"))
def grp(g):
    if g == "static": return [n for n in SN if n.startswith("sf_static")]
    if g == "d10_nogap": return [n for n in SN if n.startswith("sf_d10") and "gap" not in n and "nlines" not in n]
    if g == "static_d10": return grp("static") + grp("d10")
    if g == "all": return list(SN)
    return [n for n in SN if n.startswith(f"sf_{g}_")]
sc = [SN.index(n) for n in grp(a.sf)]
Xs = [np.asarray(S[i])[:, sc] if a.sf_only else np.concatenate([np.asarray(F[i]), np.asarray(S[i])[:, sc]], 1) for i in (tr, va, te)]
if a.extra == "queens":
    FN = json.load(open(R / "research/gbm_search/out/feats_v3m_v2.names.json")); col = lambda X, n: X[:, FN.index(n)]
    def qfeats(X):
        q = (col(X, "queens_us") > 0).astype(np.float32) + (col(X, "queens_them") > 0)
        return np.stack([q, col(X, "mat_us") + col(X, "mat_them") - 9 * (col(X, "queens_us") + col(X, "queens_them"))], 1)
    Xs = [np.concatenate([X, qfeats(X)], 1) for X in Xs]
t0 = time.time()
g = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.5, learning_rate=a.lr, num_leaves=255, min_child_samples=1000,
                      subsample=0.8, subsample_freq=1, colsample_bytree=a.colsample, reg_lambda=10, n_estimators=a.n, verbose=-1, n_jobs=a.threads,
                      random_state=a.seed).fit(Xs[0], y[tr], sample_weight=w[tr])
curve = [(k, float(spearmanr(g.predict(Xs[1], num_iteration=k), y[va])[0])) for k in range(a.every, a.n + 1, a.every)]
best = max(curve, key=lambda c: c[1])[0]
np.savez(R / "research/harness/preds" / f"{a.name}.npz", val=g.predict(Xs[1], num_iteration=best), test=g.predict(Xs[2], num_iteration=best))
g.booster_.save_model(str(Path(__file__).parent / f"{a.name}.txt"), num_iteration=best)
json.dump(grp(a.sf), open(Path(__file__).parent / f"{a.name}.cols.json", "w"))  # SF columns after the 127
r = harness.evaluate(a.name, notes=f"EXP-20261207-sfd10 arm {a.sf}: {'no' if a.sf_only else '127'} feats + {len(sc)} SF feats {grp(a.sf)}; subset {a.subset} (n_train {len(tr)}); extra {a.extra or 'none'}; seed {a.seed} colsample {a.colsample}; lr {a.lr}; trees by VAL Spearman {best} of {a.n}; curve {curve}")
print(f"{a.name}: best iters {best}; test spearman={r['spearman']:.4f} pearson={r['pearson']:.4f} lift={r['lift']:.3f} tweedie={r['tweedie']:.4f} ({time.time()-t0:.0f}s)", flush=True)
