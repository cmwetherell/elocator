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
a = ap.parse_args()
tr, va, te, y = harness.load_split(); w = np.load(harness.SPLIT_EVAL)["w"]
F = np.load(Path(__file__).parent / "out/feats_v3m_v2.npy", mmap_mode="r"); tr = np.sort(tr)
Xtr, Xv, Xt = np.asarray(F[tr]), np.asarray(F[va]), np.asarray(F[te])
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
r = harness.evaluate(a.name, notes=f"dataset v2 (SF19 labels, dedup + weights, +829K new, +opening); gbm_v3m_reg1 recipe (255 leaves, min_child 1000, "
                                   f"l2 10, colsample 0.8) lr {a.lr}; trees chosen by VAL Spearman: {best} of {a.n}; curve {curve}")
print(f"{a.name}: best iters {best}; test spearman={r['spearman']:.4f} pearson={r['pearson']:.4f} lift={r['lift']:.3f} tweedie={r['tweedie']:.4f} ({time.time()-t0:.0f}s)", flush=True)
