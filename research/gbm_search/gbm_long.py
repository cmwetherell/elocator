"""GBM on dataset v2 with the tree count chosen by VAL Spearman (the project's selection endpoint) instead of early stopping
on val Tweedie deviance, which stops while val Spearman is still rising (research/gbm_search/ablate_v2.py, arm B).
    ELOCATOR_SPLIT=v2 python3 gbm_long.py NAME --lr 0.02 --n 4000 --every 250 [--threads 4]
Saves the booster truncated at the chosen iteration, harness preds, and registers the run."""
import argparse, sys, time, json
from pathlib import Path
import numpy as np, lightgbm as lgb
from scipy.stats import spearmanr
H = Path(__file__).resolve().parents[1] / "harness"; sys.path.insert(0, str(H)); import harness
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--lr", type=float, default=0.02); ap.add_argument("--n", type=int, default=4000)
ap.add_argument("--every", type=int, default=250); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--leaves", type=int, default=255)
ap.add_argument("--cols", default="all", help="all | board42 | board74 | maia53 | simple9")
ap.add_argument("--subset", default="all", help="all | orig (original positions only) | frac<f> (random share of train, seed 0)")
a = ap.parse_args()
tr, va, te, y = harness.load_split(); w = np.load(harness.SPLIT_EVAL)["w"]
F = np.load(Path(__file__).parent / "out/feats_v3m_v2.npy", mmap_mode="r"); tr = np.sort(tr)
NAMES = json.load(open(Path(__file__).parent / "out/feats_v3m_v2.names.json"))
SIMPLE9 = ["mat_us", "mat_them", "mat_diff", "phase", "n_pieces", "n_legal", "in_check", "queens_us", "queens_them"]
cols = dict(all=list(range(127)), board42=list(range(42)), board74=list(range(74)), maia53=list(range(74, 127)),
            simple9=[NAMES.index(n) for n in SIMPLE9])[a.cols]
if a.subset == "orig": tr = tr[tr < int(np.load(harness.SPLIT_EVAL)["n1"])]
elif a.subset.startswith("frac"): tr = np.sort(np.random.default_rng(0).permutation(tr)[: int(len(tr) * float(a.subset[4:]))])
Xtr, Xv, Xt = (np.asarray(F[i])[:, cols] for i in (tr, va, te))
t0 = time.time()
g = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.5, learning_rate=a.lr, num_leaves=a.leaves, min_child_samples=1000,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10, n_estimators=a.n, verbose=-1, n_jobs=a.threads,
                      random_state=0).fit(Xtr, y[tr], sample_weight=w[tr])
curve = []
for k in range(a.every, a.n + 1, a.every):
    curve.append((k, float(spearmanr(g.predict(Xv, num_iteration=k), y[va])[0]))); print(f"  {a.name} iters {k}: val spearman {curve[-1][1]:.4f}", flush=True)
best = max(curve, key=lambda c: c[1])[0]
np.savez(H / "preds" / f"{a.name}.npz", val=g.predict(Xv, num_iteration=best), test=g.predict(Xt, num_iteration=best))
g.booster_.save_model(str(Path(__file__).parent / "out" / f"{a.name}.txt"), num_iteration=best)
r = harness.evaluate(a.name, notes=f"cols {a.cols} ({len(cols)}), subset {a.subset} (n_train {len(tr)}); dataset v2 (SF19 labels, dedup + weights, +829K new, +opening); gbm_v3m_reg1 recipe (255 leaves, min_child 1000, "
                                   f"l2 10, colsample 0.8) lr {a.lr}; trees chosen by VAL Spearman: {best} of {a.n}; curve {curve}")
print(f"{a.name}: best iters {best}; test spearman={r['spearman']:.4f} pearson={r['pearson']:.4f} lift={r['lift']:.3f} tweedie={r['tweedie']:.4f} ({time.time()-t0:.0f}s)", flush=True)
