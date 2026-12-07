"""Why does the dataset-v2 GBM rank (Spearman) below the old GBM while Pearson/deviance/lift improve?
A: original train rows only (deduped, SF19 labels) - isolates labels from added data. B: all v2 rows, 1,500 trees, no early stop.
Same recipe as gbm_v3m_reg1; curves of val/test Spearman and Pearson by iteration."""
import sys, numpy as np, lightgbm as lgb
from scipy.stats import spearmanr, pearsonr
sys.path.insert(0, "research/harness"); import harness
arm = sys.argv[1]; tr, va, te, y = harness.load_split(); s = np.load(harness.SPLIT_EVAL); n1 = int(s["n1"]); w = s["w"]
F = np.load("research/gbm_search/out/feats_v3m_v2.npy", mmap_mode="r")
if arm == "A": tr = tr[tr < n1]
Xtr = np.asarray(F[np.sort(tr)]); tr = np.sort(tr); Xv, Xt = np.asarray(F[va]), np.asarray(F[te])
p = dict(objective="tweedie", tweedie_variance_power=1.5, learning_rate=0.02, num_leaves=255, min_child_samples=1000, subsample=0.8, subsample_freq=1,
         colsample_bytree=0.8, reg_lambda=10, n_estimators=1500 if arm == "B" else 700, verbose=-1, n_jobs=4, random_state=0)
g = lgb.LGBMRegressor(**p).fit(Xtr, y[tr], sample_weight=w[tr])
print(f"arm {arm}: n_train {len(tr)}", flush=True)
for k in (200, 314, 400, 500, 700, 1000, 1500):
    if k > p["n_estimators"]: break
    pv, pt = g.predict(Xv, num_iteration=k), g.predict(Xt, num_iteration=k)
    print(f"  {arm} iters {k:4d}: val sp {spearmanr(pv, y[va])[0]:.4f} pe {pearsonr(pv, y[va])[0]:.4f} | test sp {spearmanr(pt, y[te])[0]:.4f} pe {pearsonr(pt, y[te])[0]:.4f}", flush=True)
